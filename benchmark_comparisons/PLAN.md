# Overnight Pipeline Plan — khaled-dev-2 (2026-12-18)

Prep for the teammate's unified `run_full_eval.sh` overnight run, plus the
GPU library-reference contract (`lib_references/`) and bottleneck classification
for slides.

## OPEN QUESTIONS (answer before the overnight run; defaults below apply if unanswered)

1. **nqueens in the lib comparison?** XL (N=19) Triton autotune alone took ~3 h
   (job 15907). A GPU lib reference for a bitmask DFS is not a library call —
   it would be a custom CUDA kernel. DEFAULT: **skip nqueens** in
   `kernels_eval/my_kernels_lib.txt` (keep it in the Triton eval only).
2. **Template A vs B preference?** DEFAULT: Template A (PyTorch/cuBLAS via
   `torch`) everywhere a library match exists; no new `cuda_refs.cu` entries
   (keeps the teammate's `.cu` file untouched, avoids rebuild risk overnight).
3. **Datatype for the lib comparison?** DEFAULT: `-d fp32-if-allowed` (the
   harness default; f64-only kernels run f64 automatically).
4. **Numba DB merge step:** skipped per your decision (teammates handle it);
   `run_full_eval.sh` auto-skips Step 2 when `--numba-db` is absent.

## Plan

1. `kernels_eval/my_kernels_lib.txt` — the 12 kernels (minus nqueens = 11)
   for `lib_compare_eval.sh`.
2. `rooflining/benchmarks_my_kernels_lib.txt` — roofline mappings for the same
   set (names verified in `rooflining/benchmarks_khaled.txt`).
3. Eleven `<module_name>_lib.py` files (Template A, torch):
   - subset_sum → DP over sums, torch scatter-add per item (caveat: sequential
     dependency; run on GPU with per-item kernel)
   - addusxx_g / newdxx_g → torch complex einsum contractions (exact same math)
   - comet_int4_gemm → popcount planes + 4 int32 torch matmuls (exact)
   - distribution_search → vectorized scan+bisection in torch (exact algorithm)
   - eigh_test → torch.linalg.eigh on b^-1/2 reduction (exact algorithm, cuSOLVER)
   - householder_qr → torch.linalg.lstsq / QR (caveat: library QR, not the
     explicit reflector form; outputs Q, R, x graded)
   - largest_eigenval → torch.linalg.eigvalsh + select (exact)
   - lu_solver → batched torch.linalg.solve on (KLON, NCLV, NCLV) (caveat:
     pivoted solve vs unpivoted factor+substitute; zqlhs output layout differs —
     graded outputs are zqlhs+zqxn, so use explicit batched LU without pivoting
     to match layout)
   - mixed_precision_ir → torch fp32 LU (torch.linalg.lu + solve) + fp64
     refinement loop (exact algorithm)
   - portfolio_optimization → torch matmul (exact)
4. Smoke-test each at preset S inside one GPU allocation.
5. `run_full_eval.sh --file kernels_eval/my_kernels_lib.txt` overnight via
   sbatch (`-A dphpc`, `bash -lc`, time limit), no `--numba-db`.
6. Bottleneck classification + main claim for slides (from roofline results
   already in `results/ncu_roofline_16140/` + eval medians).

## Status log

- [x] Survey: lib contract, harness mechanics, all 12 module/func names, yaml
      specs, references read.
- [ ] PLAN.md (this file)
- [ ] kernels_eval + roofline files
- [ ] 11 _lib.py files
- [ ] Smoke tests at S
- [ ] Overnight launch
- [ ] Classification + slides summary
- [ ] Final review
