#!/usr/bin/env python3
"""Merge evaluation bundles (zip archives + Numba SQLite DBs) and render all offline plots.

Combines per-contributor bundles from ``run_full_eval.sh`` (typically in
``results/all/*.zip``) together with a master Numba baseline database into a
single unified directory (default: ``results/merged_all/``) and runs all
offline plotting pipelines (overall + per-dwarf):

  1. Triton vs. Numba speedups  (``hpcagent-bench plot kernel-speedups``, overall + per-dwarf)
  2. Roofline + launch overhead (``rooflining/plot_roofline.py``, overall + per-category/dwarf)
  3. Triton vs. GPU libraries   (``lib_references/compare_eval.py --plot-only``, overall + per-dwarf)

Safety guarantees:
  - Uses loose ``numba*.db`` file(s) in ``--input-dir`` (or explicit ``--numba-db``)
    as the master Numba baseline instead of stale Numba DBs bundled inside older zips.
  - Builds ``dbs/merged_aligned.db`` + ``kernels_aligned.txt`` containing ONLY
    kernels where Triton and Numba have validated, timed rows with the EXACT
    same ``(preset, datatype)`` so ``kernel-speedups`` never compares mismatched
    presets or precisions (e.g., Triton at L vs. Numba at XL).
  - Emits a full alignment and missing-data audit to stdout and ``merge_report.txt``.

Examples:
  # Merge results/all/ and generate all overall + per-dwarf plots (no GPU needed)
  uv run python merge_eval_bundles.py --clean

  # Merge only (works anywhere with plain Python 3, skips matplotlib/uv plots)
  python3 merge_eval_bundles.py --clean --no-plot

  # Specify explicit Numba DB(s) as the master baseline
  uv run python merge_eval_bundles.py --clean \
      --numba-db results/all/numba_XL-if-possible_fp32-if-allowed.db
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import pathlib
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import zipfile
from typing import Any

CSV_FIELDS = [
    "kernel",
    "lib_module",
    "has_untimed_hook",
    "preset",
    "datatype",
    "status",
    "triton_median_ms",
    "lib_median_ms",
    "lib_python_median_ms",
    "lib_min_ms",
    "lib_prep_ms",
    "lib_over_triton",
    "triton_over_lib",
    "lib_validated",
    "fairness",
    "library",
    "api",
    "caveat",
    "upstream_alt",
    "error",
]

CANON_KEY_COLS = ("run", "column", "kernel", "preset", "datatype")

DWARF_ORDER = [
    "backtrack_branch_bound",
    "combinational_logic",
    "dense_linear_algebra",
    "dynamic_programming",
    "finite_state_machine",
    "graph_traversal",
    "graphical_models",
    "map_reduce",
    "n_body_methods",
    "sparse_linear_algebra",
    "spectral_methods",
    "structured_grids",
    "unstructured_grids",
]


def _geomean(vals: list[float]) -> float | None:
    pos = [v for v in vals if v is not None and v > 0 and math.isfinite(v)]
    if not pos:
        return None
    return math.exp(sum(math.log(v) for v in pos) / len(pos))


def _is_valid_timed(row: dict[str, Any]) -> bool:
    ms = row.get("median_ms")
    return (
        row.get("status") == "ok"
        and row.get("validated") == 1
        and ms is not None
        and float(ms) > 0
    )


def _prefer_row(new: dict[str, Any], old: dict[str, Any]) -> bool:
    """Return True if ``new`` should replace ``old`` for the same canon key."""
    new_ok = _is_valid_timed(new)
    old_ok = _is_valid_timed(old)
    if new_ok != old_ok:
        return new_ok
    return int(new.get("ts_ms") or 0) >= int(old.get("ts_ms") or 0)


def _read_canon_rows_from_bytes(db_bytes: bytes) -> tuple[int, list[str], list[dict[str, Any]]]:
    with tempfile.NamedTemporaryFile(suffix=".db") as tf:
        tf.write(db_bytes)
        tf.flush()
        return _read_canon_rows_from_path(pathlib.Path(tf.name))


def _read_canon_rows_from_path(db_path: pathlib.Path) -> tuple[int, list[str], list[dict[str, Any]]]:
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        version = int(con.execute("PRAGMA user_version").fetchone()[0])
        cols = [r[1] for r in con.execute("PRAGMA table_info(canon)").fetchall()]
        rows = [dict(r) for r in con.execute("SELECT * FROM canon").fetchall()]
        return version, cols, rows
    finally:
        con.close()


def _write_canon_db(
    out_path: pathlib.Path,
    template_db_bytes: bytes,
    rows: list[dict[str, Any]],
) -> None:
    """Create a valid HPCAgent-Bench SQLite DB using ``template_db_bytes`` for full schema."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        out_path.unlink()
    out_path.write_bytes(template_db_bytes)

    con = sqlite3.connect(out_path)
    try:
        tables = [
            r[0]
            for r in con.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
        ]
        con.execute("PRAGMA foreign_keys = OFF")
        for t in tables:
            con.execute(f'DELETE FROM "{t}"')

        cols = [r[1] for r in con.execute("PRAGMA table_info(canon)").fetchall()]
        col_sql = ", ".join(f'"{c}"' for c in cols)
        placeholders = ", ".join("?" for _ in cols)
        insert_sql = f"INSERT OR REPLACE INTO canon ({col_sql}) VALUES ({placeholders})"

        for row in rows:
            con.execute(insert_sql, [row.get(c) for c in cols])
        con.commit()
    finally:
        con.close()


def _load_dwarf_mapping(repo_root: pathlib.Path) -> tuple[list[str], dict[str, str]]:
    """Return ``(canonical_kernel_order, kernel_to_dwarf)`` from ``kernels_eval/``."""
    order: list[str] = []
    kernel_to_dwarf: dict[str, str] = {}
    ke_dir = repo_root / "kernels_eval"

    # Parse all_kernels.txt first (preserves canonical ordering + # <dwarf> headers)
    all_file = ke_dir / "all_kernels.txt"
    if all_file.is_file():
        current_dwarf = ""
        for line in all_file.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s:
                continue
            if s.startswith("#"):
                cand = s.lstrip("#").strip()
                if cand in DWARF_ORDER:
                    current_dwarf = cand
                continue
            order.append(s)
            if current_dwarf:
                kernel_to_dwarf[s] = current_dwarf

    # Fill any missing kernels from individual kernels_eval/<dwarf>.txt files
    for dwarf in DWARF_ORDER:
        df = ke_dir / f"{dwarf}.txt"
        if not df.is_file():
            continue
        for line in df.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s and not s.startswith("#"):
                kernel_to_dwarf.setdefault(s, dwarf)
                if s not in order:
                    order.append(s)

    return order, kernel_to_dwarf


def _build_lib_payload(
    rows: list[dict[str, Any]],
    gpu: str,
    warmup: int,
    repeat: int,
    triton_source: str,
) -> tuple[dict[str, Any], float | None, float | None, int, int]:
    exact_ratios: list[float] = []
    all_ratios: list[float] = []
    presets = sorted({str(r.get("preset", "")) for r in rows if r.get("preset")})
    for r in rows:
        rat = r.get("lib_over_triton")
        if rat is not None and r.get("status") == "ok":
            all_ratios.append(float(rat))
            if r.get("fairness") == "exact":
                exact_ratios.append(float(rat))
    gm_exact = _geomean(exact_ratios)
    gm_all = _geomean(all_ratios)
    preset_label = presets[0] if len(presets) == 1 else "+".join(presets) or "XL"
    payload = {
        "gpu": gpu or "NVIDIA GeForce RTX 5060 Ti",
        "preset": preset_label,
        "datatype": "fp32-if-allowed",
        "warmup": warmup,
        "repeat": repeat,
        "triton_source": triton_source,
        "geomean_lib_over_triton_exact": gm_exact,
        "geomean_lib_over_triton_all": gm_all,
        "results": rows,
    }
    return payload, gm_exact, gm_all, len(exact_ratios), len(all_ratios)


def _is_plottable_lib_row(row: dict[str, Any]) -> bool:
    return bool(
        row.get("status") == "ok"
        and row.get("lib_median_ms")
        and row.get("triton_median_ms")
    )


def _detect_python_cmd(repo_root: pathlib.Path) -> list[str]:
    """Choose a command prefix capable of running the repo's plotting scripts."""
    uv_bin = shutil.which("uv") or str(pathlib.Path.home() / ".local" / "bin" / "uv")
    if pathlib.Path(uv_bin).is_file():
        return [uv_bin, "run", "python"]
    for venv_name in (".venv-x86", ".venv-arm64", ".venv"):
        py = repo_root / venv_name / "bin" / "python"
        if py.is_file():
            return [str(py)]
    return [sys.executable]


def _detect_hpcagent_cmd(repo_root: pathlib.Path) -> list[str]:
    uv_bin = shutil.which("uv") or str(pathlib.Path.home() / ".local" / "bin" / "uv")
    if pathlib.Path(uv_bin).is_file():
        return [uv_bin, "run", "hpcagent-bench"]
    for venv_name in (".venv-x86", ".venv-arm64", ".venv"):
        cli = repo_root / venv_name / "bin" / "hpcagent-bench"
        if cli.is_file():
            return [str(cli)]
    cli = shutil.which("hpcagent-bench")
    if cli:
        return [cli]
    return [sys.executable, "-m", "hpcagent_bench.cli"]


class _TeeLogger:
    """Mirror Python stdout/stderr and streamed subprocess output to console + log file."""

    def __init__(self, log_path: pathlib.Path) -> None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_path = log_path
        self._file = log_path.open("w", encoding="utf-8", buffering=1)
        self._orig_stdout = sys.stdout
        self._orig_stderr = sys.stderr

    def write(self, text: str, *, err: bool = False) -> int:
        stream = self._orig_stderr if err else self._orig_stdout
        stream.write(text)
        stream.flush()
        self._file.write(text)
        self._file.flush()
        return len(text)

    def run_logged(self, cmd: list[str], *, cwd: pathlib.Path) -> int:
        """Run ``cmd``, streaming combined stdout+stderr live to both console and log file."""
        proc = subprocess.Popen(
            cmd,
            cwd=cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            self.write(line)
        return proc.wait()

    def close(self) -> None:
        self._file.close()


class _TeeStream:
    def __init__(self, logger: _TeeLogger, *, err: bool = False) -> None:
        self._logger = logger
        self._err = err

    def write(self, text: str) -> int:
        return self._logger.write(text, err=self._err)

    def flush(self) -> None:
        pass


def _parse_ignored_kernels(ignore_args: list[str] | None, ignore_file: str | None) -> set[str]:
    ignored: set[str] = set()
    for item in ignore_args or []:
        for tok in re.split(r"[\s,]+", item.strip()):
            if tok:
                ignored.add(tok)
    if ignore_file:
        fp = pathlib.Path(ignore_file)
        if not fp.is_file():
            raise FileNotFoundError(f"--ignore-file not found: {fp}")
        for line in fp.read_text(encoding="utf-8").splitlines():
            s = line.split("#", 1)[0].strip()
            if s:
                ignored.add(s)
    return ignored


def _roofline_kernel_name(fname: str) -> str | None:
    """Map a roofline per-kernel artifact filename to its kernel name."""
    for suffix in (".meta.json", ".discovered.json", ".csv"):
        if fname.endswith(suffix):
            return fname[: -len(suffix)]
    if fname.endswith(".ncu-repz"):
        stem = fname[: -len(".ncu-repz")]
        return re.sub(r"_g\d+$", "", stem)
    return None


def _dwarf_title(dwarf: str) -> str:
    return dwarf.replace("_", " ").title()


def merge_bundles(args: argparse.Namespace) -> int:
    repo_root = pathlib.Path(__file__).resolve().parent
    input_dir = pathlib.Path(args.input_dir).resolve()
    out_dir = pathlib.Path(args.out_dir).resolve()

    if not input_dir.is_dir():
        print(f"ERROR: input directory does not exist: {input_dir}", file=sys.stderr)
        return 1

    zips = sorted(input_dir.glob("*.zip"), key=lambda p: (p.stat().st_mtime, p.name))
    if not zips:
        print(f"ERROR: no .zip bundles found in {input_dir}", file=sys.stderr)
        return 1

    if args.numba_db:
        numba_dbs = [pathlib.Path(p).resolve() for p in args.numba_db]
        for p in numba_dbs:
            if not p.is_file():
                print(f"ERROR: specified --numba-db not found: {p}", file=sys.stderr)
                return 1
    else:
        numba_dbs = sorted(
            input_dir.glob("numba*.db"), key=lambda p: (p.stat().st_mtime, p.name)
        )

    if args.clean and out_dir.exists():
        shutil.rmtree(out_dir)

    try:
        ignored_kernels = _parse_ignored_kernels(args.ignore, args.ignore_file)
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = pathlib.Path(args.log_file).resolve() if args.log_file else (out_dir / "merge_and_plot.log")
    logger = _TeeLogger(log_path)
    orig_stdout, orig_stderr = sys.stdout, sys.stderr
    sys.stdout = _TeeStream(logger, err=False)  # type: ignore[assignment]
    sys.stderr = _TeeStream(logger, err=True)  # type: ignore[assignment]
    try:
        return _merge_bundles_impl(
            args, repo_root, input_dir, out_dir, zips, numba_dbs, ignored_kernels, logger
        )
    finally:
        sys.stdout = orig_stdout
        sys.stderr = orig_stderr
        logger.close()


def _merge_bundles_impl(
    args: argparse.Namespace,
    repo_root: pathlib.Path,
    input_dir: pathlib.Path,
    out_dir: pathlib.Path,
    zips: list[pathlib.Path],
    numba_dbs: list[pathlib.Path],
    ignored_kernels: set[str],
    logger: _TeeLogger,
) -> int:
    dbs_dir = out_dir / "dbs"
    roofline_dir = out_dir / "roofline"
    lib_dir = out_dir / "lib_compare"
    lib_by_dwarf_dir = lib_dir / "by_dwarf"
    lib_plots_dir = lib_dir / "plots"
    lib_plots_dwarf_dir = lib_plots_dir / "by_dwarf"
    plots_dir = out_dir / "plots"
    plots_dwarf_dir = plots_dir / "by_dwarf"
    dwarf_tags_dir = out_dir / "dwarf_tags"
    for d in (
        dbs_dir,
        roofline_dir,
        lib_dir,
        lib_by_dwarf_dir,
        lib_plots_dir,
        lib_plots_dwarf_dir,
        plots_dir,
        plots_dwarf_dir,
        dwarf_tags_dir,
    ):
        d.mkdir(parents=True, exist_ok=True)

    # Track highest-schema DB bytes to use as schema template
    template_version = -1
    template_cols: list[str] = []
    template_bytes: bytes | None = None

    triton_merged: dict[tuple[Any, ...], dict[str, Any]] = {}
    triton_sources: dict[str, str] = {}
    numba_merged: dict[tuple[Any, ...], dict[str, Any]] = {}
    warnings_list: list[str] = []

    roofline_seen: dict[str, str] = {}
    lib_results_by_kernel: dict[str, dict[str, Any]] = {}
    lib_sources: dict[str, str] = {}
    lib_meta_gpu = ""
    lib_meta_warmup = 1
    lib_meta_repeat = 10

    # 1. Read loose / explicit master Numba DB(s)
    numba_source_desc: list[str] = []
    if numba_dbs:
        for ndb in numba_dbs:
            ver, cols, rows = _read_canon_rows_from_path(ndb)
            numba_source_desc.append(f"{ndb.name} (schema v{ver}, {len(rows)} rows)")
            if ver > template_version:
                template_version, template_cols, template_bytes = ver, cols, ndb.read_bytes()
            for r in rows:
                if r.get("column") != "numba":
                    continue
                if str(r.get("kernel", "")) in ignored_kernels:
                    continue
                key = tuple(r[c] for c in CANON_KEY_COLS)
                if key not in numba_merged or _prefer_row(r, numba_merged[key]):
                    numba_merged[key] = r
    else:
        warnings_list.append(
            f"No loose numba*.db found in {input_dir}; falling back to Numba DBs inside zips."
        )

    # 2. Read all zip bundles (Triton DBs, Roofline files, Lib-compare JSONs)
    zip_summaries: list[str] = []
    for zpath in zips:
        z_triton_cnt = 0
        z_roof_kernels: set[str] = set()
        z_lib_cnt = 0

        with zipfile.ZipFile(zpath, "r") as zf:
            for member in zf.namelist():
                if member.endswith("/"):
                    continue
                parts = pathlib.PurePosixPath(member).parts
                fname = parts[-1]

                # DB files
                if fname.endswith(".db") and "dbs" in parts:
                    raw = zf.read(member)
                    ver, cols, rows = _read_canon_rows_from_bytes(raw)
                    if ver > template_version:
                        template_version, template_cols, template_bytes = ver, cols, raw

                    if fname.startswith("triton_"):
                        for r in rows:
                            if r.get("column") != "triton":
                                continue
                            kname = str(r["kernel"])
                            if kname in ignored_kernels:
                                continue
                            z_triton_cnt += 1
                            key = tuple(r[c] for c in CANON_KEY_COLS)
                            if key in triton_merged:
                                warnings_list.append(
                                    f"Duplicate Triton key {key}: {zpath.name} vs {triton_sources.get(kname)}"
                                )
                            if key not in triton_merged or _prefer_row(r, triton_merged[key]):
                                triton_merged[key] = r
                                triton_sources[kname] = zpath.name
                    elif fname.startswith("numba_") and not numba_dbs:
                        numba_source_desc.append(f"{zpath.name}::{fname} (schema v{ver}, {len(rows)} rows)")
                        for r in rows:
                            if r.get("column") != "numba":
                                continue
                            if str(r.get("kernel", "")) in ignored_kernels:
                                continue
                            key = tuple(r[c] for c in CANON_KEY_COLS)
                            if key not in numba_merged or _prefer_row(r, numba_merged[key]):
                                numba_merged[key] = r

                # Roofline per-kernel artifacts
                elif "roofline" in parts:
                    if fname.startswith("roofline_summary") or fname.startswith("roofline_"):
                        continue
                    if fname.endswith((".png", ".pdf", ".log")):
                        continue
                    if fname.endswith(".ncu-repz") and not args.include_ncu_repz:
                        continue
                    rkname = _roofline_kernel_name(fname)
                    if rkname is not None:
                        if rkname in ignored_kernels:
                            continue
                        if fname.endswith(".meta.json"):
                            if rkname in roofline_seen and roofline_seen[rkname] != zpath.name:
                                warnings_list.append(
                                    f"Duplicate roofline kernel '{rkname}': overwriting {roofline_seen[rkname]} with {zpath.name}"
                                )
                            roofline_seen[rkname] = zpath.name
                            z_roof_kernels.add(rkname)
                        dest = roofline_dir / fname
                        dest.write_bytes(zf.read(member))

                # Library comparison JSON (may live in lib_compare/ or plots_roofline_lib/)
                elif fname.startswith("lib_compare_") and fname.endswith(".json"):
                    payload = json.loads(zf.read(member).decode("utf-8"))
                    if isinstance(payload, dict):
                        if not lib_meta_gpu and payload.get("gpu"):
                            lib_meta_gpu = str(payload["gpu"])
                        if payload.get("warmup") is not None:
                            lib_meta_warmup = int(payload["warmup"])
                        if payload.get("repeat") is not None:
                            lib_meta_repeat = int(payload["repeat"])
                        res_list = payload.get("results", [])
                    else:
                        res_list = payload
                    for row in res_list:
                        kname = str(row.get("kernel", ""))
                        if not kname or kname in ignored_kernels:
                            continue
                        if kname in lib_results_by_kernel and lib_sources[kname] != zpath.name:
                            warnings_list.append(
                                f"Duplicate lib_compare kernel '{kname}': overwriting {lib_sources[kname]} with {zpath.name}"
                            )
                        lib_results_by_kernel[kname] = row
                        lib_sources[kname] = zpath.name
                        z_lib_cnt += 1

        zip_summaries.append(
            f"  - {zpath.name}: triton={z_triton_cnt}, roofline={len(z_roof_kernels)}, lib_compare={z_lib_cnt}"
        )

    if template_bytes is None:
        print("ERROR: no SQLite databases found in inputs.", file=sys.stderr)
        return 1

    missing_canon_cols = [c for c in CANON_KEY_COLS if c not in template_cols]
    if missing_canon_cols:
        print(f"ERROR: template DB missing required canon columns: {missing_canon_cols}", file=sys.stderr)
        return 1

    # 3. Check Triton vs. Numba alignment (Numba DB is master)
    triton_by_kernel: dict[str, list[dict[str, Any]]] = {}
    for r in triton_merged.values():
        triton_by_kernel.setdefault(str(r["kernel"]), []).append(r)

    numba_by_kernel: dict[str, list[dict[str, Any]]] = {}
    for r in numba_merged.values():
        numba_by_kernel.setdefault(str(r["kernel"]), []).append(r)

    aligned_rows: list[dict[str, Any]] = []
    aligned_kernels: list[str] = []
    preset_mismatches: list[tuple[str, list[tuple[str, str]], list[tuple[str, str]]]] = []
    dtype_mismatches: list[tuple[str, str, list[str], list[str]]] = []
    missing_numba: list[tuple[str, str, str]] = []
    unaligned_invalid: list[tuple[str, str]] = []

    canon_order, kernel_to_dwarf = _load_dwarf_mapping(repo_root)
    order_rank = {k: i for i, k in enumerate(canon_order)}

    def _sort_kernels(ks: set[str] | list[str]) -> list[str]:
        return sorted(ks, key=lambda k: (order_rank.get(k, 10_000), k))

    for k in _sort_kernels(list(triton_by_kernel.keys())):
        t_rows = triton_by_kernel[k]
        t_valid = [r for r in t_rows if _is_valid_timed(r)]
        n_rows = numba_by_kernel.get(k, [])
        n_valid = [r for r in n_rows if _is_valid_timed(r)]

        if not n_rows:
            t0 = t_valid[0] if t_valid else t_rows[0]
            missing_numba.append((k, str(t0["preset"]), str(t0["datatype"])))
            continue
        if not t_valid:
            unaligned_invalid.append(
                (k, f"triton not validated/timed ({t_rows[0].get('status')}/{t_rows[0].get('failure')})")
            )
            continue
        if not n_valid:
            unaligned_invalid.append(
                (k, f"numba not validated/timed ({n_rows[0].get('status')}/{n_rows[0].get('failure')})")
            )
            continue

        # Numba is master: prefer XL if master has multiple presets, pick Triton matching (preset, datatype)
        n_valid_sorted = sorted(
            n_valid, key=lambda r: (0 if r["preset"] == "XL" else 1, -int(r.get("ts_ms") or 0))
        )
        matched_pair: tuple[dict[str, Any], dict[str, Any]] | None = None
        for nr in n_valid_sorted:
            for tr in t_valid:
                if tr["preset"] == nr["preset"] and tr["datatype"] == nr["datatype"]:
                    matched_pair = (tr, nr)
                    break
            if matched_pair is not None:
                break

        if matched_pair is not None:
            aligned_rows.extend(matched_pair)
            aligned_kernels.append(k)
        else:
            t_presets = {str(r["preset"]) for r in t_valid}
            n_presets = {str(r["preset"]) for r in n_valid}
            common_presets = sorted(t_presets & n_presets)
            if common_presets:
                p = common_presets[0]
                t_dt = sorted({str(r["datatype"]) for r in t_valid if r["preset"] == p})
                n_dt = sorted({str(r["datatype"]) for r in n_valid if r["preset"] == p})
                dtype_mismatches.append((k, p, t_dt, n_dt))
            else:
                t_pd = sorted({(str(r["preset"]), str(r["datatype"])) for r in t_valid})
                n_pd = sorted({(str(r["preset"]), str(r["datatype"])) for r in n_valid})
                preset_mismatches.append((k, t_pd, n_pd))

    extra_numba_only = _sort_kernels(set(numba_by_kernel) - set(triton_by_kernel))
    invalid_numba_extra = [
        (
            k,
            f"{numba_by_kernel[k][0].get('preset')}/{numba_by_kernel[k][0].get('datatype')} "
            f"status={numba_by_kernel[k][0].get('status')} failure={numba_by_kernel[k][0].get('failure')!r}",
        )
        for k in extra_numba_only
        if not any(_is_valid_timed(r) for r in numba_by_kernel[k])
    ]

    # Check roofline and lib_compare completeness against Triton DB
    triton_kernel_set = set(triton_by_kernel)
    roofline_csv_kernels = {
        p.name[: -len(".csv")]
        for p in roofline_dir.glob("*.csv")
        if not p.name.startswith("roofline_")
    }
    roofline_meta_kernels = {
        p.name[: -len(".meta.json")] for p in roofline_dir.glob("*.meta.json")
    }
    roofline_complete = roofline_csv_kernels & roofline_meta_kernels
    missing_roofline = _sort_kernels(triton_kernel_set - roofline_complete)
    missing_lib_compare = _sort_kernels(triton_kernel_set - set(lib_results_by_kernel))

    # 4. Write merged SQLite DBs + overall & per-dwarf kernel tag files
    triton_db_out = dbs_dir / "triton_all.db"
    numba_db_out = dbs_dir / "numba_all.db"
    merged_all_db_out = dbs_dir / "merged_all.db"
    merged_aligned_db_out = dbs_dir / "merged_aligned.db"

    _write_canon_db(triton_db_out, template_bytes, list(triton_merged.values()))
    _write_canon_db(numba_db_out, template_bytes, list(numba_merged.values()))
    _write_canon_db(
        merged_all_db_out,
        template_bytes,
        list(triton_merged.values()) + list(numba_merged.values()),
    )
    _write_canon_db(merged_aligned_db_out, template_bytes, aligned_rows)

    aligned_kernels_file = out_dir / "kernels_aligned.txt"
    aligned_kernels_file.write_text(
        "\n".join(aligned_kernels) + ("\n" if aligned_kernels else ""), encoding="utf-8"
    )

    triton_kernels_file = out_dir / "kernels_triton.txt"
    triton_kernels_file.write_text(
        "\n".join(_sort_kernels(list(triton_kernel_set))) + ("\n" if triton_kernel_set else ""),
        encoding="utf-8",
    )

    # Per-dwarf aligned tag files (for per-dwarf Triton vs. Numba speedup plots)
    aligned_by_dwarf: dict[str, list[str]] = {}
    for k in aligned_kernels:
        dwarf = kernel_to_dwarf.get(k, "other")
        aligned_by_dwarf.setdefault(dwarf, []).append(k)

    dwarf_speedup_tags: list[tuple[str, pathlib.Path, int]] = []
    all_dwarfs = [*DWARF_ORDER, *(d for d in sorted(aligned_by_dwarf) if d not in DWARF_ORDER)]
    for dwarf in all_dwarfs:
        ks = aligned_by_dwarf.get(dwarf, [])
        if not ks:
            continue
        tag_path = dwarf_tags_dir / f"speedups_{dwarf}.txt"
        tag_path.write_text("\n".join(ks) + "\n", encoding="utf-8")
        dwarf_speedup_tags.append((dwarf, tag_path, len(ks)))

    # 5. Write merged overall + per-dwarf lib_compare JSON + CSV
    ordered_lib_rows = [
        lib_results_by_kernel[k] for k in _sort_kernels(list(lib_results_by_kernel.keys()))
    ]
    lib_payload, gm_exact, gm_all, n_exact, n_all = _build_lib_payload(
        ordered_lib_rows,
        lib_meta_gpu,
        lib_meta_warmup,
        lib_meta_repeat,
        str(triton_db_out),
    )

    lib_json_out = lib_dir / "lib_compare_all.json"
    lib_csv_out = lib_dir / "lib_compare_all.csv"
    lib_json_out.write_text(json.dumps(lib_payload, indent=2), encoding="utf-8")
    with lib_csv_out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(ordered_lib_rows)

    lib_by_dwarf: dict[str, list[dict[str, Any]]] = {}
    for r in ordered_lib_rows:
        dwarf = kernel_to_dwarf.get(str(r["kernel"]), "other")
        lib_by_dwarf.setdefault(dwarf, []).append(r)

    dwarf_lib_jsons: list[tuple[str, pathlib.Path, int]] = []
    lib_dwarfs = [*DWARF_ORDER, *(d for d in sorted(lib_by_dwarf) if d not in DWARF_ORDER)]
    for dwarf in lib_dwarfs:
        drows = lib_by_dwarf.get(dwarf, [])
        plottable = [r for r in drows if _is_plottable_lib_row(r)]
        if not plottable:
            continue
        d_payload, _, _, _, _ = _build_lib_payload(
            drows,
            lib_meta_gpu,
            lib_meta_warmup,
            lib_meta_repeat,
            str(triton_db_out),
        )
        d_json = lib_by_dwarf_dir / f"lib_compare_{dwarf}.json"
        d_json.write_text(json.dumps(d_payload, indent=2), encoding="utf-8")
        dwarf_lib_jsons.append((dwarf, d_json, len(plottable)))

    # 6. Build and print Alignment & Missing-Data Report
    triton_hw = sorted(
        {(r.get("node", ""), r.get("gpu", ""), r.get("execution", "")) for r in triton_merged.values()}
    )
    numba_hw = sorted(
        {(r.get("node", ""), r.get("cpu", ""), r.get("execution", "")) for r in numba_merged.values()}
    )

    report_lines: list[str] = [
        "=" * 78,
        "HPCAgent-Bench Bundle Merge & Alignment Report",
        "=" * 78,
        f"Input dir:         {input_dir}",
        f"Output dir:        {out_dir}",
        f"Log file:          {logger.log_path}",
        f"Template schema:   v{template_version}",
        *(
            [f"Ignored kernels:   {', '.join(sorted(ignored_kernels))} ({len(ignored_kernels)})"]
            if ignored_kernels
            else []
        ),
        "",
        f"Zip bundles merged ({len(zips)}):",
        *zip_summaries,
        "",
        f"Master Numba DB source(s) ({len(numba_source_desc)}):",
        *[f"  - {s}" for s in numba_source_desc],
        "",
        "Hardware / Data Sources:",
        f"  Triton (node, gpu, exec): {triton_hw}",
        f"  Numba  (node, cpu, exec): {numba_hw}",
        "",
        "Merged Totals:",
        f"  Triton kernels (dbs/triton_all.db):         {len(triton_by_kernel)}",
        f"  Numba kernels  (dbs/numba_all.db):          {len(numba_by_kernel)}",
        f"  Strictly aligned Triton+Numba pairs:        {len(aligned_kernels)}  -> dbs/merged_aligned.db ({len(dwarf_speedup_tags)} dwarfs)",
        f"  Roofline kernels (roofline/*.csv+meta):     {len(roofline_complete)}",
        f"  Lib-compare kernels (lib_compare_all.json): {len(ordered_lib_rows)} ({len(dwarf_lib_jsons)} plottable dwarfs)",
    ]
    if gm_exact is not None:
        report_lines.append(f"    Geomean Lib/Triton (exact, n={n_exact}): {gm_exact:.3f}x")
    if gm_all is not None:
        report_lines.append(f"    Geomean Lib/Triton (all,   n={n_all}): {gm_all:.3f}x")

    report_lines.extend(["", "Alignment & Missing-Data Audit:"])
    if not (
        preset_mismatches
        or dtype_mismatches
        or missing_numba
        or unaligned_invalid
        or missing_roofline
        or missing_lib_compare
    ):
        report_lines.append("  All Triton kernels are 100% aligned with Numba, Roofline, and Lib-compare!")
    else:
        if preset_mismatches:
            report_lines.append(f"  [EXCLUDED FROM merged_aligned.db] Preset mismatches ({len(preset_mismatches)}):")
            for k, t_pd, n_pd in preset_mismatches:
                report_lines.append(f"    - {k}: triton={t_pd} vs numba={n_pd}")
        if dtype_mismatches:
            report_lines.append(f"  [EXCLUDED FROM merged_aligned.db] Datatype mismatches ({len(dtype_mismatches)}):")
            for k, p, t_dt, n_dt in dtype_mismatches:
                report_lines.append(f"    - {k} (preset {p}): triton={t_dt} vs numba={n_dt}")
        if missing_numba:
            report_lines.append(f"  [EXCLUDED FROM merged_aligned.db] Missing Numba baseline ({len(missing_numba)}):")
            for k, p, dt in missing_numba:
                report_lines.append(f"    - {k} (triton is {p}, {dt})")
        if unaligned_invalid:
            report_lines.append(f"  [EXCLUDED FROM merged_aligned.db] Unvalidated / untimed ({len(unaligned_invalid)}):")
            for k, reason in unaligned_invalid:
                report_lines.append(f"    - {k}: {reason}")
        if missing_roofline:
            report_lines.append(
                f"  Missing Roofline (.csv/.meta.json) ({len(missing_roofline)}): {', '.join(missing_roofline)}"
            )
        if missing_lib_compare:
            report_lines.append(
                f"  Missing Lib-compare ({len(missing_lib_compare)}): {', '.join(missing_lib_compare)}"
            )

    if extra_numba_only:
        report_lines.append("")
        report_lines.append(
            f"  Extra Numba kernels waiting for Triton bundle ({len(extra_numba_only)}): {', '.join(extra_numba_only)}"
        )
        if invalid_numba_extra:
            report_lines.append(
                "    (Untimed/failed among these: "
                + "; ".join(f"{k}: {r}" for k, r in invalid_numba_extra)
                + ")"
            )

    if warnings_list:
        report_lines.extend(["", f"Warnings ({len(warnings_list)}):"])
        report_lines.extend(f"  ! {w}" for w in warnings_list)

    rel_out = os.path.relpath(out_dir, repo_root)
    report_lines.extend(
        [
            "",
            "Plot Outputs (generated unless --no-plot is passed):",
            f"  - Speedups (overall):         {rel_out}/plots/speedups_aligned.pdf",
            f"  - Speedups (per dwarf, {len(dwarf_speedup_tags):2d}):   {rel_out}/plots/by_dwarf/speedups_<dwarf>.pdf",
            f"  - Roofline (overall + dwarf): {rel_out}/roofline/roofline_summary_*.{{png,pdf}}",
            f"  - Lib compare (overall):      {rel_out}/lib_compare/plots/lib_compare_all.{{png,pdf}}",
            f"  - Lib compare (per dwarf, {len(dwarf_lib_jsons):2d}): {rel_out}/lib_compare/plots/by_dwarf/lib_compare_<dwarf>.{{png,pdf}}",
            "=" * 78,
        ]
    )

    report_text = "\n".join(report_lines) + "\n"
    (out_dir / "merge_report.txt").write_text(report_text, encoding="utf-8")
    print(report_text, end="")

    # 7. Run all offline plotting scripts (overall + per-dwarf) unless --no-plot
    if not args.no_plot:
        py_cmd = _detect_python_cmd(repo_root)
        cli_cmd = _detect_hpcagent_cmd(repo_root)
        plot_steps: list[tuple[str, list[str]]] = []

        # 7a. Overall + per-dwarf Triton vs. Numba speedups
        if aligned_kernels:
            plot_steps.append(
                (
                    f"Triton vs. Numba speedups (overall, n={len(aligned_kernels)})",
                    [
                        *cli_cmd,
                        "plot",
                        "kernel-speedups",
                        "--canon-db",
                        str(merged_aligned_db_out),
                        "--canon-columns",
                        "triton",
                        "--baseline",
                        "numba",
                        "--tag-file",
                        str(aligned_kernels_file),
                        "--out",
                        str(plots_dir / "speedups_aligned.pdf"),
                    ],
                )
            )
            for dwarf, tag_path, cnt in dwarf_speedup_tags:
                plot_steps.append(
                    (
                        f"Triton vs. Numba speedups [{dwarf}] (n={cnt})",
                        [
                            *cli_cmd,
                            "plot",
                            "kernel-speedups",
                            "--canon-db",
                            str(merged_aligned_db_out),
                            "--canon-columns",
                            "triton",
                            "--baseline",
                            "numba",
                            "--tag-file",
                            str(tag_path),
                            "--title",
                            f"Triton vs. Numba Speedups — {_dwarf_title(dwarf)}",
                            "--out",
                            str(plots_dwarf_dir / f"speedups_{dwarf}.pdf"),
                        ],
                    )
                )

        # 7b. Roofline + per-category + launch overhead
        if roofline_complete:
            plot_steps.append(
                (
                    f"Roofline + per-dwarf + Launch Overhead (n={len(roofline_complete)})",
                    [
                        *py_cmd,
                        str(repo_root / "rooflining" / "plot_roofline.py"),
                        "--input-dir",
                        str(roofline_dir),
                        "--out-prefix",
                        str(roofline_dir / "roofline_summary"),
                        "--precision",
                        "auto",
                        "--theoretical",
                        "--alg-time",
                        "wall",
                        "--per-category",
                        "--mode",
                        "sum",
                        "--allow-inst-fallback",
                        "--canon-db",
                        str(triton_db_out),
                        "--canon-column",
                        "triton",
                    ],
                )
            )

        # 7c. Overall + per-dwarf GPU library comparison
        if any(_is_plottable_lib_row(r) for r in ordered_lib_rows):
            plot_steps.append(
                (
                    f"GPU Library Comparison (overall, n={n_all})",
                    [
                        *py_cmd,
                        str(repo_root / "lib_references" / "compare_eval.py"),
                        "--plot-only",
                        str(lib_json_out),
                        "--out-dir",
                        str(lib_plots_dir),
                    ],
                )
            )
            for dwarf, d_json, cnt in dwarf_lib_jsons:
                plot_steps.append(
                    (
                        f"GPU Library Comparison [{dwarf}] (n={cnt})",
                        [
                            *py_cmd,
                            str(repo_root / "lib_references" / "compare_eval.py"),
                            "--plot-only",
                            str(d_json),
                            "--out-dir",
                            str(lib_plots_dwarf_dir),
                        ],
                    )
                )

        any_plot_fail = False
        for label, cmd in plot_steps:
            print(f"\n>>> Plotting: {label}", flush=True)
            rc = logger.run_logged(cmd, cwd=repo_root)
            if rc != 0:
                print(f"[WARN] Plot step '{label}' exited with code {rc}.", file=sys.stderr)
                any_plot_fail = True
        if any_plot_fail:
            return 1

    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Merge HPCAgent-Bench evaluation zip bundles and Numba DB(s) and render all offline plots."
    )
    p.add_argument(
        "--input-dir",
        default="results/all",
        help="Directory containing evaluation .zip bundles and loose numba*.db file(s) (default: results/all)",
    )
    p.add_argument(
        "--numba-db",
        action="append",
        default=None,
        help="Explicit master Numba SQLite DB path(s) (repeatable). Default: auto-detect numba*.db in --input-dir.",
    )
    p.add_argument(
        "--out-dir",
        default="results/merged_all",
        help="Output directory for merged DBs, roofline files, lib_compare JSON/CSV, and plots (default: results/merged_all)",
    )
    p.add_argument(
        "--ignore",
        nargs="+",
        action="extend",
        default=[],
        metavar="KERNEL",
        help="Kernel name(s) to exclude from merged DBs, roofline, lib_compare, and plots "
        "(space- or comma-separated; repeatable).",
    )
    p.add_argument(
        "--ignore-file",
        default=None,
        help="Optional text file listing kernels to ignore (one per line, '#' comments allowed).",
    )
    p.add_argument(
        "--include-ncu-repz",
        action="store_true",
        help="Also extract .ncu-repz archives into roofline/ (not needed by plot_roofline.py).",
    )
    p.add_argument(
        "--clean",
        action="store_true",
        help="Remove existing --out-dir before merging to avoid stale files.",
    )
    p.add_argument(
        "--log-file",
        default=None,
        help="Path to write full console log (default: <out-dir>/merge_and_plot.log).",
    )
    p.add_argument(
        "--no-plot",
        action="store_true",
        help="Merge data and write audit report only, skipping all offline plotting steps.",
    )
    return p


def main() -> int:
    return merge_bundles(build_parser().parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
