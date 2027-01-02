# Reproduction Guide

Reproduces all **Numba CPU baselines** (Euler) and **GPU evaluations** (student cluster: Triton, GPU libraries/CUDA references, combined speedup plot, Nsight Compute roofline profiling, and system metadata for the artifact appendix). All kernels run at preset `XL` (`fp32-if-allowed`, 10 timed repetitions), except `hmm_forward` which is pinned to preset `L` via `kernels_eval/preset_l_kernels.txt`.

---

## 1. Numba CPU Baseline (Euler)

1. Connect to Euler, check out the repository, and run the one-time setup script on a login node:

```bash
git clone --branch update-evaluation https://github.com/schreadr/HPCAgent-Bench.git
cd HPCAgent-Bench
./reproduce/setup_euler.sh
```

2. Submit the baseline evaluation (1-hour per-kernel timeout):

  ```bash
  sbatch reproduce/run_euler.sh
  ```

  To follow the log run 
  ```bash
  tail -f numba-baseline-<job_id>.out
  ```


3. Once complete, copy the generated archive `results/numba_baseline_XL_fp32-if-allowed.zip` into `results/` inside the repository on the student cluster when it says to do so in step 2.

---

## 2. Full GPU Evaluation (Student Cluster)

1. Connect to the student cluster, check out the repository, and run the one-time setup script on a login node:

```bash
git clone --branch update-evaluation https://github.com/schreadr/HPCAgent-Bench.git
cd HPCAgent-Bench
./reproduce/setup_student.sh
```

2. Copy `numba_baseline_XL_fp32-if-allowed.zip` (from Step 1) into `results/`.
3. Submit the full GPU evaluation:

```bash
sbatch reproduce/run_all.sh
```

`reproduce/run_all.sh` automatically extracts the Euler archive and runs the complete GPU evaluation pipeline. To follow the log run
```bash
tail -f hpcagent_full_eval_<job_id>.out
```

---

## 3. Outputs

### Euler
- `results/numba_baseline_XL_fp32-if-allowed.zip` — portable archive containing the Numba DB, CPU `system_info.{md,json}`, and per-kernel logs (`eval_logs/*_numba.log`)
- `numba-baseline-<job_id>.out` — Slurm job log

### Student Cluster
- `results/full_eval_XL_fp32-if-allowed_<TIMESTAMP>/` and matching `.zip` archive:
  - `result_table.md` — markdown summary & per-kernel table (runtimes + 95% CIs, speedups vs. Numba/Lib, empirical & algorithmic roofline %, bottleneck, memory amplification)
  - `plots/speedups_XL_fp32-if-allowed.{pdf,png}` + `-kernels.csv` / `-summary.csv` — combined speedup figure & tables (**Numba 1× baseline**, **Triton**, **GPU Library**)
  - `dbs/` — `triton_*.db`, `lib_*.db`, `numba_*.db`, and 3-way `merged_*.db`
  - `lib_compare/` — `lib_compare_XL_fp32-if-allowed.{csv,json}` and `plots/lib_compare_XL_fp32-if-allowed.{pdf,png}`
  - `roofline/` — Nsight Compute reports (`*.ncu-repz`, `*.csv`), `roofline_summary.csv`, `roofline_summary_subkernels.csv`, and roofline plots (`roofline_summary_*.{pdf,png}`)
  - `system_info.{md,json}` & `numba_system_info.{md,json}` — GPU and CPU hardware/software specs for the artifact appendix
  - `manifest.txt` & `logs/` — exit codes, pipeline logs, and per-kernel logs
- `hpcagent_full_eval_<job_id>.{out,err}` — Slurm job logs (in repository root)
