# Full Benchmark Reproduction Guide

This folder provides the end-to-end commands to reproduce:
1. The **Numba CPU baseline** on **Euler** (`XL` preset, with `hmm_forward` pinned to `L` via `kernels_eval/preset_l_kernels.txt`), and
2. The **Full GPU evaluation** on the **student cluster** (Triton evaluation, GPU library/CUDA comparison, combined Numba + Lib + Triton speedup plot, Nsight Compute roofline profiling with `NCU_SAMPLES_PER_KERNEL=5`, and artifact appendix system metadata).

---

## 1. Numba CPU Baseline (Euler)

1. Connect to Euler and navigate to your Numba evaluation directory (containing `numba_eval.sh`, `kernels_eval/all_kernels.txt`, and `kernels_eval/preset_l_kernels.txt`).
2. Submit the baseline sweep with a **1-hour (`3600s`) per-kernel timeout** in a single `sbatch` command:

```bash
sbatch --time=24:00:00 numba_eval.sh \
    --file all_kernels.txt \
    --preset-l-file preset_l_kernels.txt \
    -p XL -r 10 -t 3600 -d fp32-if-allowed
```

3. After the job finishes, copy the resulting Numba database **and** its sibling artifact system-info files into `results/` in your repository checkout on the student cluster:
   - `results/numba_XL_fp32-if-allowed.db`
   - `results/numba_XL_fp32-if-allowed_system_info.md`
   - `results/numba_XL_fp32-if-allowed_system_info.json`

*(Placing the `*_system_info.{md,json}` files next to `results/numba_XL_fp32-if-allowed.db` lets `run_full_eval.sh` automatically bundle the Euler CPU metadata alongside the GPU node metadata.)*

---

## 2. Full GPU Evaluation (Student Cluster)

1. Connect to the student cluster and navigate to the repository root (`HPCAgent-Bench/`).
2. Submit the full GPU evaluation pipeline in a single `sbatch` command:

```bash
sbatch reproduce/run_all.sh
```

`reproduce/run_all.sh` loads `node_setup.sh`, uses `NCU_SAMPLES_PER_KERNEL=5` (default), and executes:

```bash
./run_full_eval.sh \
    --numba-db results/numba_XL_fp32-if-allowed.db \
    --file all_kernels.txt \
    --preset-l-file preset_l_kernels.txt \
    --roofline-file rooflining/benchmarks_all_kernels.txt \
    -p XL -r 10 -d fp32-if-allowed \
    --clean-triton-db --rebuild-libs
```

*(You can pass extra flags to `run_full_eval.sh` if needed, e.g. `sbatch reproduce/run_all.sh --run-name final_eval`.)*

---

## 3. Where to Find the Outputs

### Euler (Numba Baseline)
All paths are relative to the Euler working directory where `sbatch` was submitted:
- **Baseline database:** `results/numba_XL_fp32-if-allowed.db`
- **Artifact appendix system info (CPU node):**
  - `results/numba_XL_fp32-if-allowed_system_info.md`
  - `results/numba_XL_fp32-if-allowed_system_info.json`
- **Per-kernel logs:** `eval_logs/<kernel>_numba.log`
- **Slurm job output:** `numba-baseline-<job_id>.out`

### Student Cluster (Full GPU Evaluation)
Every run creates a timestamped bundle directory and a self-contained zip archive under `results/`:
- **Bundle directory:** `results/full_eval_XL_fp32-if-allowed_<YYYYMMDD_HHMMSS>/`
- **Complete archive:** `results/full_eval_XL_fp32-if-allowed_<YYYYMMDD_HHMMSS>.zip`
- **Slurm stdout / stderr:** `hpcagent_full_eval_<job_id>.out` and `hpcagent_full_eval_<job_id>.err` (in the repo root)

Inside the bundle directory (and `.zip`):
- **`plots/`** — Combined **Numba (1×) + Triton + GPU Library / Custom CUDA** speedup figure and tables:
  - `speedups_XL_fp32-if-allowed.pdf` / `.png`
  - `speedups_XL_fp32-if-allowed-kernels.csv` (per-kernel ms & speedups)
  - `speedups_XL_fp32-if-allowed-summary.csv` (geomeans, 95% CIs, win/loss counts)
- **`dbs/`** — SQLite canon databases (`triton_XL_fp32-if-allowed.db`, `lib_XL_fp32-if-allowed.db`, `numba_XL_fp32-if-allowed.db`, and 3-way `merged_XL_fp32-if-allowed.db`, also synced to `results/merged_XL_fp32-if-allowed.db`)
- **`lib_compare/`** — Per-kernel library comparison CSV/JSON (`lib_compare_XL_fp32-if-allowed.{csv,json}`) and companion `Triton vs. GPU Reference` plot (`lib_compare/plots/lib_compare_XL_fp32-if-allowed.{pdf,png}`)
- **`roofline/`** — Nsight Compute reports (`*.ncu-repz`, `*.csv`, `*.meta.json`), `profiled_kernels.log`, summary tables (`roofline_summary.csv`, `roofline_summary_subkernels.csv`), and empirical/algorithmic roofline plots (`roofline_summary_*.{pdf,png}`)
- **`system_info.md` & `system_info.json`** — Complete GPU node hardware, driver, CUDA, compiler, Python/package, Slurm, and Git metadata for the artifact appendix
- **`numba_system_info.md` & `numba_system_info.json`** — Bundled Euler CPU node metadata (automatically copied when present next to `--numba-db`)
- **`manifest.txt` & `logs/`** — Step exit codes, run metadata, master pipeline log (`00_pipeline.log`), step logs (`00`–`04`), and per-kernel Triton logs (`logs/triton_kernels/`)
