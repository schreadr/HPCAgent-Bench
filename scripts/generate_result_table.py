#!/usr/bin/env python3
"""Generate a publication-ready Markdown results table (`result_table.md`) from a
`run_full_eval.sh` output bundle (or explicit DB/JSON/CSV paths).

Combines:
  - Numba CPU baseline runtimes & 95% bootstrap CIs (`dbs/numba_*.db` or `dbs/merged_*.db`)
  - Triton GPU runtimes & 95% bootstrap CIs (`dbs/triton_*.db` or `dbs/merged_*.db`)
  - GPU library reference runtimes & 95% bootstrap CIs (`lib_compare/lib_compare_*.json`)
  - Nsight Compute empirical & algorithmic roofline attainment (`roofline/roofline_summary.csv`)

Uses only the Python standard library and NumPy so it works offline on any machine.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import pathlib
import sqlite3
import statistics
import sys
from typing import Any

import numpy as np

DEAD_BAND = 1.01


def _bootstrap_median_ci95(samples: list[float], n_boot: int = 2000) -> tuple[float, float] | None:
    arr = np.asarray([x for x in samples if isinstance(x, (int, float)) and math.isfinite(x) and x > 0], dtype=float)
    if arr.size < 2:
        return None
    rng = np.random.default_rng(0)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    meds = np.median(arr[idx], axis=1)
    lo, hi = np.percentile(meds, [2.5, 97.5])
    if math.isfinite(lo) and math.isfinite(hi):
        return float(lo), float(hi)
    return None


def _geomean_ci95(vals: list[float], n_boot: int = 4000) -> tuple[float, float, float] | None:
    arr = np.asarray([v for v in vals if isinstance(v, (int, float)) and math.isfinite(v) and v > 0], dtype=float)
    if arr.size == 0:
        return None
    logs = np.log(arr)
    gm = float(np.exp(np.mean(logs)))
    if arr.size < 2:
        return gm, gm, gm
    rng = np.random.default_rng(0)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    boot = np.exp(np.mean(logs[idx], axis=1))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return gm, float(lo), float(hi)


def _fmt_ms(val: float | None) -> str:
    if val is None or not math.isfinite(val):
        return "—"
    if val >= 1000.0:
        return f"{val:.1f}"
    if val >= 100.0:
        return f"{val:.1f}"
    if val >= 10.0:
        return f"{val:.2f}"
    if val >= 1.0:
        return f"{val:.2f}"
    return f"{val:.3f}"


def _fmt_ms_ci(med: float | None, samples: list[float] | None, *, include_ci: bool = True) -> str:
    if med is None or not math.isfinite(med):
        return "—"
    base = _fmt_ms(med)
    if not include_ci or not samples or len(samples) < 2:
        return base
    ci = _bootstrap_median_ci95(samples)
    if ci is None:
        return base
    return f"{base} [{_fmt_ms(ci[0])}, {_fmt_ms(ci[1])}]"


def _fmt_ratio(val: float | None) -> str:
    if val is None or not math.isfinite(val) or val <= 0:
        return "—"
    if val >= 100.0:
        return f"{val:.1f}×"
    if val >= 10.0:
        return f"{val:.1f}×"
    return f"{val:.2f}×"


def _fmt_pct(val: float | None, *, na_label: str = "—") -> str:
    if val is None or not math.isfinite(val):
        return na_label
    return f"{val:.1f}%"


def _load_canon_column(db_path: pathlib.Path, column: str) -> dict[str, dict[str, Any]]:
    if not db_path.is_file():
        return {}
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        cols = {row[1] for row in conn.execute("PRAGMA table_info(canon)")}
        has_reps = "reps_ms" in cols
        q = (
            'SELECT kernel, preset, datatype, median_ms, validated, status, ts_ms'
            + (', reps_ms' if has_reps else '')
            + ' FROM canon WHERE "column" = ?'
        )
        rows = conn.execute(q, (column,)).fetchall()
    finally:
        conn.close()

    out: dict[str, dict[str, Any]] = {}
    for raw in rows:
        k = str(raw[0])
        preset = str(raw[1] or "")
        dtype = str(raw[2] or "")
        med = float(raw[3]) if isinstance(raw[3], (int, float)) and math.isfinite(raw[3]) and raw[3] > 0 else None
        validated = raw[4] == 1
        status = str(raw[5] or "")
        ts = int(raw[6] or 0)
        reps: list[float] = []
        if has_reps and isinstance(raw[7], str) and raw[7]:
            try:
                reps = [
                    float(x)
                    for x in json.loads(raw[7])
                    if isinstance(x, (int, float)) and math.isfinite(x) and x > 0
                ]
            except Exception:
                reps = []
        if med is None and reps:
            med = float(statistics.median(reps))

        prio = (1 if (validated and status == "ok" and med is not None) else 0, ts)
        prev = out.get(k)
        if prev is None or prio >= prev["_prio"]:
            out[k] = {
                "preset": preset,
                "datatype": dtype,
                "median_ms": med,
                "validated": validated,
                "status": status,
                "reps_ms": reps,
                "_prio": prio,
            }
    return out


def _load_lib_json(path: pathlib.Path) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        return {}
    if path.suffix.lower() == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        rows = payload.get("results", payload) if isinstance(payload, dict) else payload
    else:
        with path.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))

    out: dict[str, dict[str, Any]] = {}
    for r in rows:
        k = str(r.get("kernel") or "").strip()
        if not k:
            continue
        status = str(r.get("status") or "")
        med_raw = r.get("lib_median_ms")
        med = float(med_raw) if med_raw not in (None, "") and math.isfinite(float(med_raw)) and float(med_raw) > 0 else None
        val_raw = r.get("lib_validated")
        validated = val_raw is True or str(val_raw).lower() == "true"
        reps = [
            float(x)
            for x in (r.get("lib_native_samples_ms") or [])
            if isinstance(x, (int, float)) and math.isfinite(x) and x > 0
        ]
        out[k] = {
            "status": status,
            "median_ms": med,
            "validated": validated,
            "reps_ms": reps,
            "library": str(r.get("library") or ""),
            "preset": str(r.get("preset") or ""),
            "datatype": str(r.get("datatype") or ""),
        }
    return out


def _load_roofline_csv(path: pathlib.Path) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        return {}
    out: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            k = str(r.get("benchmark") or "").strip()
            if not k:
                continue

            def _f(name: str) -> float | None:
                v = r.get(name)
                if v in (None, ""):
                    return None
                try:
                    x = float(v)
                    return x if math.isfinite(x) else None
                except ValueError:
                    return None

            out[k] = {
                "category": str(r.get("category") or ""),
                "precision": str(r.get("precision") or ""),
                "resolved_dtype": str(r.get("resolved_dtype") or ""),
                "op_kind": str(r.get("op_kind") or ""),
                "alg_op_kind": str(r.get("alg_op_kind") or ""),
                "emp_pct": _f("pct_of_roof"),
                "alg_pct": _f("alg_pct_of_roof"),
                "mem_amp": _f("mem_traffic_amp"),
                "launch_ovh": _f("launch_overhead_ratio"),
                "bottleneck": str(r.get("bottleneck") or ""),
                "triage": str(r.get("triage_diagnosis") or ""),
                "rationale": str(r.get("model_rationale") or ""),
            }
    return out


def _parse_kernel_file_with_categories(path: pathlib.Path) -> list[tuple[str, str]]:
    """Return [(kernel, category_from_comment)] preserving file order."""
    out: list[tuple[str, str]] = []
    cur_cat = ""
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("#"):
            cand = s.lstrip("#").strip()
            if cand and " " not in cand and "/" not in cand:
                cur_cat = cand
            continue
        k = s.split("#", 1)[0].strip()
        if k:
            out.append((k, cur_cat))
    return out


def _short_dtype(rf: dict[str, Any], tr: dict[str, Any]) -> str:
    alg_op = (rf.get("alg_op_kind") or rf.get("op_kind") or "").upper()
    if alg_op in ("INT_OP", "INST"):
        return "int"
    dt = (rf.get("resolved_dtype") or tr.get("datatype") or rf.get("precision") or "").lower()
    if dt in ("float32", "fp32"):
        return "fp32"
    if dt in ("float64", "fp64"):
        return "fp64"
    if dt in ("int32", "int64"):
        return dt
    return dt or "—"


def _short_bound(rf: dict[str, Any]) -> str:
    if not rf:
        return "—"
    triage = rf.get("triage", "")
    ovh = rf.get("launch_ovh")
    if "Launch" in triage or (ovh is not None and ovh > 2.0):
        return "Ovh"
    bneck = rf.get("bottleneck", "").lower()
    if "compute" in bneck:
        return "Comp"
    if "memory" in bneck:
        return "Mem"
    return "—"


def _short_lib_name(raw: str) -> str:
    if not raw:
        return ""
    s = raw.replace("NVIDIA ", "").replace(" (CCCL)", "")
    for prefix, short in (
        ("cuSOLVER + cuBLAS", "cuSOLVER+cuBLAS"),
        ("cuBLAS + CUB", "cuBLAS+CUB"),
        ("cuSPARSE (torch.sparse CSR)", "cuSPARSE"),
        ("cuDNN (PyTorch F.conv3d)", "cuDNN"),
        ("cuDNN (torch conv2d)", "cuDNN"),
        ("cuBLAS (torch.mm)", "cuBLAS"),
        ("PyTorch / cuSOLVER + cuBLAS", "PyTorch/cuSOLVER"),
        ("PyTorch / cuSOLVER", "PyTorch/cuSOLVER"),
        ("PyTorch / cuBLAS float64 GEMM", "PyTorch/cuBLAS"),
        ("PyTorch / cuBLAS", "PyTorch/cuBLAS"),
        ("PyTorch (complex einsum)", "PyTorch"),
        ("PyTorch (vectorized DP)", "PyTorch"),
        ("PyTorch (vectorized)", "PyTorch"),
        ("torchdiffeq (PyTorch)", "torchdiffeq"),
    ):
        if s.startswith(prefix):
            return short
    return s


def _first_match(directory: pathlib.Path, pattern: str) -> pathlib.Path | None:
    if not directory.is_dir():
        return None
    hits = sorted(directory.glob(pattern))
    return hits[0] if hits else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=pathlib.Path, default=None, help="Full eval bundle directory")
    parser.add_argument("--triton-db", type=pathlib.Path, default=None)
    parser.add_argument("--numba-db", type=pathlib.Path, default=None)
    parser.add_argument("--lib-json", type=pathlib.Path, default=None)
    parser.add_argument("--roofline-csv", type=pathlib.Path, default=None)
    parser.add_argument("--kernel-file", type=pathlib.Path, default=None)
    parser.add_argument("--out", type=pathlib.Path, default=None, help="Output Markdown path (default: <run-dir>/result_table.md)")
    args = parser.parse_args()

    run_dir = args.run_dir
    dbs_dir = (run_dir / "dbs") if run_dir else pathlib.Path(".")

    triton_db = args.triton_db or (
        _first_match(dbs_dir, "triton_*.db") or _first_match(dbs_dir, "merged_*.db")
    )
    numba_db = args.numba_db or (
        _first_match(dbs_dir, "numba_*.db") or _first_match(dbs_dir, "merged_*.db")
    )
    lib_json = args.lib_json or (
        (_first_match(run_dir / "lib_compare", "lib_compare_*.json") if run_dir else None)
        or (_first_match(run_dir / "lib_compare", "lib_compare_*.csv") if run_dir else None)
    )
    roofline_csv = args.roofline_csv or (
        (run_dir / "roofline" / "roofline_summary.csv") if run_dir else None
    )
    out_md = args.out or ((run_dir / "result_table.md") if run_dir else pathlib.Path("result_table.md"))

    triton = _load_canon_column(triton_db, "triton") if triton_db else {}
    numba = _load_canon_column(numba_db, "numba") if numba_db else {}
    libs = _load_lib_json(lib_json) if lib_json else {}
    roof = _load_roofline_csv(roofline_csv) if roofline_csv else {}

    # Determine kernel list & category ordering
    ordered: list[tuple[str, str]] = []
    if args.kernel_file and args.kernel_file.is_file():
        ordered = _parse_kernel_file_with_categories(args.kernel_file)
    else:
        repo_all = pathlib.Path(__file__).resolve().parent.parent / "kernels_eval" / "all_kernels.txt"
        cat_lookup = dict(_parse_kernel_file_with_categories(repo_all)) if repo_all.is_file() else {}
        keys = sorted(set(triton.keys()) | set(roof.keys()) | set(libs.keys()))
        ordered = [(k, (roof.get(k, {}).get("category") or cat_lookup.get(k, "other"))) for k in keys]
        ordered.sort(key=lambda kc: (kc[1], kc[0]))

    # Collect provenance metadata if present in run_dir
    gpu_desc = ""
    cpu_desc = ""
    git_desc = ""
    preset_default = "XL"
    dtype_default = "fp32-if-allowed"
    if run_dir:
        gpu_sys = run_dir / "system_info.json"
        if gpu_sys.is_file():
            try:
                gs = json.loads(gpu_sys.read_text(encoding="utf-8"))
                g_info = gs.get("gpu", {})
                gpus = g_info.get("nvidia_smi_gpus") or []
                tdevs = g_info.get("torch_cuda_devices") or []
                if gpus:
                    gpu_desc = f"{gpus[0].get('name', '?')} (Driver {gpus[0].get('driver_version', '?')}, CUDA {g_info.get('driver_cuda_version', '?')})"
                elif tdevs:
                    gpu_desc = f"{tdevs[0].get('name', '?')} (CC {tdevs[0].get('compute_capability', '?')}, CUDA {g_info.get('torch_cuda_version', '?')})"
                rc = gs.get("run_config", {})
                preset_default = rc.get("preset", preset_default)
                dtype_default = rc.get("datatype", dtype_default)
                g = gs.get("git", {})
                if g.get("available"):
                    git_desc = f"`{g.get('branch')}` @ `{str(g.get('commit', ''))[:10]}`"
            except Exception:
                pass
        numba_sys = run_dir / "numba_system_info.json"
        if numba_sys.is_file():
            try:
                ns = json.loads(numba_sys.read_text(encoding="utf-8"))
                ncpu = ns.get("cpu", {})
                cpu_desc = f"{ncpu.get('model_name', '?')} ({ncpu.get('affinity_cpu_count', '?')} cores)"
            except Exception:
                pass

    # Build table rows & aggregate stats
    spd_numba_vals: list[float] = []
    spd_lib_vals: list[float] = []
    emp_vals: list[float] = []
    alg_vals: list[float] = []
    numba_wins = numba_losses = numba_ties = 0
    lib_wins = lib_losses = lib_ties = 0
    forced_l_kernels: list[str] = []
    has_emp_only = False

    table_lines: list[str] = [
        "| Category | Kernel | Dtype | Numba (ms) | Triton (ms, 95% CI) | Lib (ms, 95% CI) | vs. Numba | vs. Lib | Emp. Roof (%) | Alg. Roof (%) | Bound | Mem Amp |",
        "| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |",
    ]

    for k, cat_hint in ordered:
        tr = triton.get(k, {})
        nb = numba.get(k, {})
        lb = libs.get(k, {})
        rf = roof.get(k, {})

        cat = rf.get("category") or cat_hint or "—"
        preset_k = tr.get("preset") or lb.get("preset") or nb.get("preset") or preset_default
        k_disp = f"`{k}`"
        if preset_k and preset_k != preset_default:
            k_disp += "†"
            forced_l_kernels.append(f"`{k}` ({preset_k})")

        dtype_s = _short_dtype(rf, tr)

        nb_ok = nb.get("validated") and nb.get("status") == "ok" and nb.get("median_ms") is not None
        tr_ok = tr.get("validated") and tr.get("status") == "ok" and tr.get("median_ms") is not None
        lb_ok = lb.get("validated") and lb.get("status") == "ok" and lb.get("median_ms") is not None

        nb_ms = nb["median_ms"] if nb_ok else None
        tr_ms = tr["median_ms"] if tr_ok else None
        lb_ms = lb["median_ms"] if lb_ok else None

        nb_cell = _fmt_ms(nb_ms) if nb_ok else ("FAIL" if nb else "—")
        tr_cell = _fmt_ms_ci(tr_ms, tr.get("reps_ms"), include_ci=True) if tr_ok else ("FAIL" if tr else "—")
        if lb_ok:
            lib_tag = _short_lib_name(lb.get("library", ""))
            lb_cell = _fmt_ms_ci(lb_ms, lb.get("reps_ms"), include_ci=True)
            if lib_tag:
                lb_cell += f" ({lib_tag})"
        elif lb.get("status") == "missing_lib":
            lb_cell = "N/A (uninstalled)"
        elif lb.get("status") in ("error", "validation_failed"):
            lb_cell = "FAIL"
        else:
            lb_cell = "—"

        spd_nb = (nb_ms / tr_ms) if (nb_ms and tr_ms) else None
        spd_lb = (lb_ms / tr_ms) if (lb_ms and tr_ms) else None

        if spd_nb is not None:
            spd_numba_vals.append(spd_nb)
            if spd_nb > DEAD_BAND:
                numba_wins += 1
            elif spd_nb < 1.0 / DEAD_BAND:
                numba_losses += 1
            else:
                numba_ties += 1
        if spd_lb is not None:
            spd_lib_vals.append(spd_lb)
            if spd_lb > DEAD_BAND:
                lib_wins += 1
            elif spd_lb < 1.0 / DEAD_BAND:
                lib_losses += 1
            else:
                lib_ties += 1

        emp_pct = rf.get("emp_pct")
        alg_pct = rf.get("alg_pct")
        if emp_pct is not None:
            emp_vals.append(emp_pct)
        if alg_pct is not None:
            alg_vals.append(alg_pct)

        is_emp_only = (emp_pct is not None) and (alg_pct is None)
        if is_emp_only:
            has_emp_only = True
        alg_cell = _fmt_pct(alg_pct, na_label="N/A*" if is_emp_only else "—")
        emp_cell = _fmt_pct(emp_pct)
        bound_cell = _short_bound(rf)
        mamp_cell = f"{rf['mem_amp']:.2f}×" if rf.get("mem_amp") is not None else "—"

        table_lines.append(
            f"| `{cat}` | {k_disp} | `{dtype_s}` | {nb_cell} | {tr_cell} | {lb_cell} | "
            f"{_fmt_ratio(spd_nb)} | {_fmt_ratio(spd_lb)} | {emp_cell} | {alg_cell} | {bound_cell} | {mamp_cell} |"
        )

    # Bottom summary row inside the main table
    gm_nb = _geomean_ci95(spd_numba_vals)
    gm_lb = _geomean_ci95(spd_lib_vals)
    gm_nb_s = f"**{_fmt_ratio(gm_nb[0])}** [{_fmt_ratio(gm_nb[1])}, {_fmt_ratio(gm_nb[2])}]" if gm_nb else "—"
    gm_lb_s = f"**{_fmt_ratio(gm_lb[0])}** [{_fmt_ratio(gm_lb[1])}, {_fmt_ratio(gm_lb[2])}]" if gm_lb else "—"
    med_emp_s = f"**{float(np.median(emp_vals)):.1f}%**" if emp_vals else "—"
    med_alg_s = f"**{float(np.median(alg_vals)):.1f}%**" if alg_vals else "—"

    table_lines.append(
        f"| **Summary** | **Geomean [95% CI] / Med.** | — | — | — | — | "
        f"{gm_nb_s} | {gm_lb_s} | {med_emp_s} | {med_alg_s} | — | — |"
    )

    # Build full markdown document
    md: list[str] = [
        "# Evaluation Results Table",
        "",
    ]
    meta_bits: list[str] = [f"**Preset:** `{preset_default}`", f"**Datatype:** `{dtype_default}`"]
    if gpu_desc:
        meta_bits.append(f"**GPU:** {gpu_desc}")
    if cpu_desc:
        meta_bits.append(f"**CPU Baseline:** {cpu_desc}")
    if git_desc:
        meta_bits.append(f"**Commit:** {git_desc}")
    md.append(" · ".join(meta_bits))
    md.append("")

    # Compact aggregate summary table
    md.extend(
        [
            "## Aggregate Summary",
            "",
            "| Metric | n | Geomean [95% CI] | Median | Wins / Ties / Losses (±1%) |",
            "| :--- | ---: | :---: | ---: | :---: |",
        ]
    )
    if gm_nb:
        md.append(
            f"| **Triton vs. Numba** (`Numba / Triton`, >1× = Triton faster) | {len(spd_numba_vals)} | "
            f"**{_fmt_ratio(gm_nb[0])}** [{_fmt_ratio(gm_nb[1])}, {_fmt_ratio(gm_nb[2])}] | "
            f"{_fmt_ratio(float(np.median(spd_numba_vals)))} | {numba_wins} / {numba_ties} / {numba_losses} |"
        )
    if gm_lb:
        md.append(
            f"| **Triton vs. GPU Library** (`Lib / Triton`, >1× = Triton faster) | {len(spd_lib_vals)} | "
            f"**{_fmt_ratio(gm_lb[0])}** [{_fmt_ratio(gm_lb[1])}, {_fmt_ratio(gm_lb[2])}] | "
            f"{_fmt_ratio(float(np.median(spd_lib_vals)))} | {lib_wins} / {lib_ties} / {lib_losses} |"
        )
    if emp_vals:
        md.append(
            f"| **Empirical Roofline Achieved (%)** | {len(emp_vals)} | "
            f"mean **{float(np.mean(emp_vals)):.1f}%** | **{float(np.median(emp_vals)):.1f}%** | — |"
        )
    if alg_vals:
        md.append(
            f"| **Algorithmic Roofline Achieved (%)** | {len(alg_vals)} | "
            f"mean **{float(np.mean(alg_vals)):.1f}%** | **{float(np.median(alg_vals)):.1f}%** | — |"
        )

    md.extend(
        [
            "",
            "## Per-Kernel Results",
            "",
            *table_lines,
            "",
            "### Notes",
            "- **Runtimes & 95% CIs:** Median CUDA-event / native runtime in milliseconds with 95% percentile bootstrap confidence intervals (2,000 resamples over timed repetitions).",
            "- **Speedups:** `vs. Numba = Numba / Triton` and `vs. Lib = Lib / Triton` (>1× means Triton is faster; `—` indicates no GPU vendor library reference).",
            "- **Roofline columns:** Percentage of empirical hardware roofline (`Emp. Roof (%)`) and theoretical algorithmic roofline (`Alg. Roof (%)`) achieved under Nsight Compute; `Bound` indicates primary bottleneck (`Mem` = memory bandwidth, `Comp` = compute/instruction issue, `Ovh` = launch/host overhead); `Mem Amp` is observed DRAM traffic divided by compulsory $B_{\\min}$.",
        ]
    )
    if forced_l_kernels:
        md.append(f"- **† Forced preset override:** {', '.join(forced_l_kernels)}.")
    if has_emp_only:
        md.append("- **`N/A*`:** Empirical-only benchmark (work-avoidant early exit skips >99% of input, so a full-input algorithmic lower bound is not applicable).")
    md.append("")

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(md), encoding="utf-8")
    print(f"Result table saved -> {out_md} ({len(ordered)} kernel(s))", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
