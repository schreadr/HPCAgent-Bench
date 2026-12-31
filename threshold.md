# Does my kernel fit Triton? One threshold for all 65 kernels

**The rule has two questions:**

1. **Is the result good?** The kernel must take at most 1.25× the best observed time. As a score: E = best observed time / Triton time ≥ **0.80**.
2. **How much work did it need?** If the optimization made a simple parallel version less than **2×** faster, parallelizing was enough (Tier 1). Otherwise it needed more work (Tier 2).

This file explains the idea, shows how to classify your own kernel in five steps, and lists the verdict for all 65 kernels.

## 1. The idea

We want to know how good a Triton kernel is compared with the best possible one. Nobody knows the best possible time, but it lies between two times that we can get:

```text
   lower bound          best possible          best observed        our Triton
   (hardware limit)     (unknown)              (fastest measured)   kernel
 ──────┼─────────────────────?──────────────────────┼────────────────────┼────►  time
```

This gives two scores between 0 and 1, where higher is better:

| Score | Formula | Question it answers |
|---|---|---|
| **E** | best observed time / Triton time | Have we measured anything faster? |
| **L** | lower-bound time / Triton time | How close are we to the hardware limit? |

- **E decides whether the kernel fits.** The best observed time is the fastest valid version of the same benchmark that **we have measured** ourselves: library, CUDA, Triton or CPU. It is not a record from a paper. If Triton itself is the fastest, E is 1. In the literature, E is called *application efficiency* ([Pennycook et al. 2016](https://arxiv.org/abs/1611.07409)): "achieved performance as a fraction of best observed performance".
- **L tells how sure we are.** If L is high, nobody can be much faster. If L is low, we don't know.

E combines two scores, which the tables also show separately:

- **GPU score = library or CUDA time / Triton time.** Is Triton competitive on the GPU? "none" means that there is no reference, so E = 1.00 then only says that we have measured nothing faster.
- **CPU score = Numba time / Triton time.** Is the GPU worth it at all? Below 1, the CPU is faster.

Both can be above 1. E is the smaller of the two, and at most 1.

**The gain tells how much the extra work brought.** E does not say how hard it was to get there, so a separate number decides between Tier 1 and Tier 2:

**gain = simple parallel Triton time / final Triton time**

The simple version is a plain parallel one: one kernel, plain tiles, autotuned. A serial version does not count. The gain uses only Triton times, so a faster CUDA version cannot move a kernel from Tier 1 to Tier 2.

## 2. The verdicts

Take the first line that applies:

| | Condition | Verdict | In words |
|---:|---|---|---|
| 1 | No run that passes validation | **Unmeasured** | Nothing to judge |
| 2 | A library solver does the main work | **Delegated** | We would be judging the library |
| 3 | Wall time / GPU time > 2 | **Host-bound** | Launching costs more than computing |
| 4 | E ≥ 0.80 and gain < 2× | **Tier 1** | "Just" parallelize and fine |
| 5 | E ≥ 0.80 and gain ≥ 2× | **Tier 2** | More work and fine |
| 6 | E < 0.80, the faster version uses a feature Triton lacks, and no pure-Triton improvement is known | **Tier 3** | Triton is the limit |
| 7 | E < 0.80 otherwise | **Unfinished** | Our code is the limit, not Triton |

Tier 1 and Tier 2 also get a **grade** for the evidence:

| Grade | Condition | Meaning |
|---|---|---|
| **A** | L ≥ 0.80 | Close to the hardware limit. Little left to gain. |
| **B** | L < 0.80 or no valid bound, and a GPU reference is at most 1.25× slower than Triton | As good as a strong competitor. Both could still miss something. |
| **C (weak ref)** | L < 0.80 or no valid bound, and every GPU reference is more than 1.25× slower | We beat a slow opponent. That is not proof. |
| **C (no ref)** | L < 0.80 or no valid bound, and there is no GPU reference | Triton is only compared with itself or the CPU. Find a reference. |

Three marks:

- **`*`** means that the simple version was not timed, so the kind of work decides for now. Fusion, plain tiling and autotuning give Tier 1*. A changed algorithm, layout or blocking gives Tier 2*.
- **provisional** (Tier 3) means that no experiment has isolated the missing feature yet. For **confirmed**, run the faster code with and without that feature.
- **repeat** means that a number is within 5% of its limit: E between 0.76 and 0.84, or a gain between 1.9× and 2.1×. Measure in at least 6 separate jobs and use a 95% confidence interval of the median. With 6 jobs that is the smallest to the largest value (96.9%); 5 jobs reach only 93.75%. If it still contains the limit, the median decides, and you mark the verdict as borderline.

## 3. Classify your own kernel

**Step 1. Collect the numbers.** Use the same preset (XL), precision and GPU for all GPU times.

| Number | Where to find it |
|---|---|
| Triton time | `triton_eval.sh` → `median_ms` in `results/triton_XL_*.db` |
| Library or CUDA time | `lib_references/lib_compare_eval.sh` → `lib_median_ms` in the CSV |
| CPU time | `numba_eval.sh` → `median_ms` in `results/numba_XL_*.db` |
| Algorithmic roof (100 × L) | `rooflining/profile_roofline.sh` → `alg_pct_of_roof` in `roofline_summary.csv` |
| Wall time / GPU time | Same file, `launch_overhead_ratio` |
| Simple Triton time | Time the first working parallel version from git: one kernel, plain tiles, autotuned |

**Step 2. Check that the comparison is fair.**

- All versions pass validation and solve the same benchmark, with the same algorithm if the benchmark prescribes one.
- All times cover the full call after warm-up, without compilation, tuning or profiler.
- The bound holds for the problem, not only for our code. Example: a bound that charges a full read of the grid for every time step is wrong if several steps can share one read. Leave the roof out in that case.

**Step 3. Run the calculator.** It needs only Python:

```bash
python3 rooflining/classify_threshold.py --triton 22.88 --ref 31.76 --simple 344.69 --roof 5.37
```

```text
GPU score = 1.39   CPU score = none
E = 1.000   gain = 15.07x   L = 0.05
verdict: Tier 2, grade C (weak ref)
```

`--cpu` and `--wall-gpu` are optional, but use them if you have the numbers. The calculator cannot see Delegated or Unmeasured (lines 1 and 2), so check those yourself.

**Step 4. If E is below 0.80, find out why.** Add one of these:

- `--fix` if you know a pure-Triton improvement that nobody has tried. The verdict is Unfinished.
- `--missing "shared memory"` if the faster version needs something Triton lacks. The verdict is Tier 3, provisional. Add `--ablation` once an experiment has confirmed it.

**Step 5. Record it.** Add or update the row in [rooflining/threshold_65.tsv](rooflining/threshold_65.tsv), then run the script without arguments to see all kernels. Update the table below too.

### Four examples

| Kernel | Triton | Best observed | E | Gain | L | Verdict |
|---|---:|---:|---:|---:|---:|---|
| `reduce_2d` | 5.30 ms | 5.10 ms (CUB) | 0.96 | 0.99× | 0.92 | **Tier 1, A**: the simple version was already good |
| `spgemm_hash` | 22.88 ms | 22.88 ms (Triton) | 1.00 | 15× | 0.05 | **Tier 2, C (weak ref)**: fastest measured, but far from the bound |
| `smith_waterman` | 40.15 ms | 23.04 ms (CUDA) | 0.57 | 138× | 0.24 | **Tier 3, provisional**: CUDA uses features Triton lacks |
| `distribution_search` | 16.58 ms | 2.90 ms (Numba) | 0.17 | not timed | 0.005 | **Unfinished**: even the CPU is faster |

## 4. Why this rule?

- **Why two questions?** They ask different things. `smith_waterman` became 138× faster, but it is still 1.75× slower than CUDA: much work, and still not good. Only the comparison with the best observed time shows that.
- **Why 2× for the gain?** [Hari et al. (2026)](https://arxiv.org/abs/2603.29010) use a "≥2× threshold" to "focus on practically significant speedups". They compare with PyTorch, and we use the value for our own simple version. It hardly matters here: the timed Tier 1 kernels gain about 1.0× and the timed Tier 2 kernels at least 2.2×.
- **Why time, and not how busy the GPU is?** A busy GPU can be doing useless work. `bout_elm_pb` went from 188.0 to 10.6 ms while its empirical roof *fell* from 90% to 83%. NVIDIA's [Compute Triage Guide](https://docs.nvidia.com/nsight-compute/ComputeTriage/index.html) says the same: "duration is the ground truth, not SOL %".
- **Why is a low roof not a failure?** The bound can be out of reach. For `nfa_frontier` it counts one step per character, but the real work is much larger. So a low L lowers the grade, not the tier.
- **Why include the CPU?** A slow GPU reference makes anything look good. `distribution_search` beats PyTorch by 54.6× and still loses to Numba.
- **Why is Tier 3 so strict?** `spgemm_hash` was called limited by Triton. A later pure-Triton version beat cuSPARSE.
- **Why 0.80?** Recent papers on GPU kernels use this level. [Xe-Forge (2026)](https://arxiv.org/abs/2605.26118) considers "≥80% efficiency" as "near-peak". Hari et al. stop optimizing when a kernel is within 25% of the hardware bound, which is also 0.80 (the lowest of the limits they tested). Both measure the distance to the *hardware*, which is our L. Using the same value for E is our own step.
- **Is it stable?** Every cutoff from 0.75 to 0.80 gives the same verdicts. From 0.81 to 0.85, only `gaussian` (0.803) would change. Check with `python3 rooflining/classify_threshold.py --cutoffs`.

The empirical roof (80%), memory amplification (1.5) and instruction expansion (12) are still useful hints for *where* to optimize. They no longer decide a tier.

**What the rule cannot do:** it does not prove that a kernel is fully optimized. And 0.80 and 2× are published conventions, not proven constants: no paper proves such a limit. Keep them fixed when new results arrive.

## 5. All 65 kernels

| Verdict | Number |
|---|---:|
| Tier 1 | 28 (19 marked `*`) |
| Tier 2 | 24 (9 marked `*`) |
| Tier 3, provisional | 4 |
| Unfinished | 4 |
| Host-bound | 2 |
| Delegated | 2 |
| Unmeasured | 1 |

The 52 kernels that fit have 16 grade A, 21 grade B, 14 grade C (weak ref) and 1 grade C (no ref). "none" means that there is no GPU reference, and "–" that there is no valid value. "†" marks 19 kernels whose CUDA code was removed from the repository on 27 December 2026. Their times were measured before that, except for `xsbench`, which we ran again with the old code. Rerunning them needs that code from git. "Audit" is the team's estimate of the remaining speedup in [optimization_state_kernel_aligned.md](optimization_state_kernel_aligned.md).

### Tier 1: simple parallelization is enough (9)

| Kernel | Gain | GPU | CPU | E | L | Grade | Why |
|---|---:|---:|---:|---:|---:|:---:|---|
| `pagerank` | 1.00× | 0.99 | 22.3 | 0.99 | 0.96 | A | Dense matrix-vector product, repeated. Tiling alone fills the memory bandwidth, like cuBLAS. |
| `reduce_2d` | 0.99× | 0.96 | 4.22 | 0.96 | 0.92 | A | Row sums. Reads the matrix once at full memory speed, like NVIDIA CUB. |
| `csv_tokenize` | not timed | 0.97† | 203 | 0.97 | 0.90 | A | Text cut into chunks, each GPU lane scans one. Memory speed is the limit. |
| `aho_corasick` | not timed | 0.97† | 187 | 0.97 | 0.90 | A | Same chunk scan as `csv_tokenize`. |
| `kmp` | not timed | 1.01† | 275 | 1.00 | 0.89 | A | Same chunk scan as `csv_tokenize`. |
| `seissol_batched_gemm` | 1.00× | 1.65 | 4.39 | 1.00 | 0.88 | A | Many tiny products with one shared 9×9 matrix. Faster than cuBLASLt (1.65×). |
| `huffman_decode` | not timed | 0.96† | 184 | 0.96 | 0.87 | A | Same chunk scan as `csv_tokenize`. |
| `utf8_validate` | not timed | 0.95† | – | 0.95 | 0.86 | A | Same chunk scan as `csv_tokenize`. Measured at size L. |
| `dfa` | not timed | 0.97† | 342 | 0.97 | 0.82 | A | Same chunk scan as `csv_tokenize`, plus a short repair step. |

The only simple version of the six text scans is serial and runs on one GPU lane. It does not count as a simple *parallel* version, so their gain is not measured. They are Tier 1 because the parallelization itself is the whole optimization.

### Tier 1*: simple version not timed (19)

| Kernel | GPU | CPU | E | L | Grade | Why |
|---|---:|---:|---:|---:|:---:|---|
| `cloudsc_init` | 0.96† | 6.12 | 0.96 | 0.92 | A | One fused pass over the arrays at memory speed. |
| `ls3df_lda_xc_potential` | none | – | 1.00 | 0.82 | A | One fused pass: one read, one write per point. |
| `icon_one_loop` | 0.93† | 18.1 | 0.93 | 0.81 | A | One fused pass. The rest is mostly launch time. |
| `cloudsc_saturation` | 0.97† | 38.9 | 0.97 | 0.78 | B | One fused pass with two exponentials per cell. L is just below 0.80. |
| `cloudsc_tidy` | 0.91† | 232 | 0.91 | 0.76 | B | One fused pass over six arrays. L is just below 0.80. |
| `cloudsc_liq_ice_frac` | 0.90† | 132 | 0.90 | 0.74 | B | One fused pass. Launch time counts in a 1.9 ms kernel and lowers L. |
| `householder_qr` | 0.86 | 3.23 | 0.86 | 0.17 | B | 0.86 of cuSOLVER, but unblocked. A blocked version could be much faster. |
| `icon_edge_grad_w` | 1.03 | – | 1.00 | – | B | Same speed as CUDA. Both wait for scattered reads. |
| `warpx_boris_push` | 1.00 | – | 1.00 | – | B | Same speed as the CUDA version, all work in registers. |
| `hotspot` | 0.98† | 43.5 | 0.98 | – | B | Same speed as CUDA, but both read the grid again for every step. Doing several steps per pass should help. |
| `icon_gather` | 0.98 | – | 0.98 | – | B | Same speed as CUDA. Both wait for scattered reads. |
| `particle_drift_kick` | 0.98 | – | 0.98 | – | B | Same speed as NVIDIA Thrust, limited by memory. |
| `portfolio_optimization` | 0.96 | 4.50 | 0.96 | – | B | Close to cuBLAS. Using the symmetry of the matrix could halve the reads. |
| `gem` | 0.89 | – | 0.89 | – | B | Close to CUDA. Limited by square roots and exponentials. |
| `rk4_ensemble` | 12.2 | 104 | 1.00 | 0.70 | C (weak ref) | State stays in registers. The only reference is slow (12× slower), so it proves little. |
| `icon_scatter` | 2.17 | 15.1 | 1.00 | 0.34 | C (weak ref) | 2.2× faster than CUDA, but many blocks update the same cells. |
| `qe_addusxx_g` | 5.44 | 157 | 1.00 | 0.14 | C (weak ref) | Beats only PyTorch. Reloads the same data for every atom; the audit expects 4× to 6×. |
| `qe_newdxx_g` | 7.45 | 94.7 | 1.00 | 0.13 | C (weak ref) | Beats only PyTorch. Same reload problem as `qe_addusxx_g`. |
| `cloudsc_lu_solver` | 2.80 | – | 1.00 | – | C (weak ref) | Beats only PyTorch (2.8×), and has no bound in our data. |

### Tier 2: fits after optimization (15)

| Kernel | Gain | GPU | CPU | E | L | Grade | Why |
|---|---:|---:|---:|---:|---:|:---:|---|
| `dbcsr` | 2.8× | 2.32 | 50.8 | 1.00 | 0.98 | A | Sorting the blocks and flattening them removed the padding. 2.3× faster than cuBLAS. |
| `harris_corner` | 2.2× | 18.2 | 63.1 | 1.00 | 0.81 | A | All stages fused, with a sliding window in registers. The NPP reference is slow. Gain confirmed in 6 jobs. |
| `bellman_ford` | 3.2× | 0.92 | 39.9 | 0.92 | 0.76 | B | Only active rows are processed. |
| `ls3df_kleinman_bylander_nonlocal` | 7.0× | 0.98 | 6.41 | 0.98 | 0.56 | B | Tiled and tuned matrix products reach cuBLAS speed. |
| `cp2k_grid_integrate` | 794× | 0.96† | – | 0.96 | 0.40 | B | Recurrences replace powers and exponentials. Almost as fast as CUDA. |
| `bout_elm_pb` | 18× | 0.97† | 96.6 | 0.97 | 0.28 | B | Nine time steps share one pass over the grid. Almost as fast as CUDA. |
| `gaussian` | 80× | 0.803 | 30.2 | 0.803 | 0.27 | B | Blocked LU instead of one row at a time. Only just above the cutoff, but 6 new jobs all gave 0.802 to 0.804. The audit lists small untried improvements (1.1× to 1.2×). |
| `cfd` | 2.5× | 0.99† | 8.58 | 0.99 | 0.24 | B | Each cell packed into one 32-byte sector. Neighbours are random, so reads stay slow, for CUDA too. |
| `xsbench` | 7.7× | 0.91† | – | 0.91 | 0.20 | B | Lookups sorted by material and energy. Limited by FP64 arithmetic. CUDA is 1.1× faster. E confirmed in 6 jobs. |
| `fv3_xppm` | 3.6× | 1.19† | 20.5 | 1.00 | 0.09 | B | FP32 pairs replace FP64, two steps per launch. 1.2× faster than CUDA. |
| `dwt2d_daubechies` | 6.2× | 5.87 | 77.4 | 1.00 | 0.74 | C (weak ref) | Row and column pass and two levels fused. L is 0.74, so little is left. |
| `kmeans` | 78× | 2.54 | 28.9 | 1.00 | 0.42 | C (weak ref) | Fast low-precision screening, exact check afterwards. 2.5× faster than cuVS. |
| `chebyshev_filter_subspace` | 11× | 8.51 | 57.6 | 1.00 | 0.07 | C (weak ref) | All polynomial degrees in one moving slab. The cuSPARSE reference is slow. |
| `spgemm_hash` | 15× | 1.39 | 415 | 1.00 | 0.05 | C (weak ref) | New one-pass hash method. 1.4× faster than cuSPARSE; the taxonomy still says Tier 3. |
| `nfa_frontier` | 160× | 1.50† | 79.7 | 1.00 | 0.003 | C (weak ref) | Equal states merged. 1.5× faster than CUDA. The bound counts one step per character, so L is unrealistically low. |

The simple versions of `fv3_xppm` and `ls3df_kleinman_bylander_nonlocal` fail validation at XL, so their gain is only indicative.

### Tier 2*: simple version not timed (9)

| Kernel | GPU | CPU | E | L | Grade | Why |
|---|---:|---:|---:|---:|:---:|---|
| `hmm_forward` | 2.01 | – | 1.00 | 0.97 | A | Works from both ends at once and halves the reads. 2× faster than cuBLAS. |
| `pathfinder` | none | – | 1.00 | 0.83 | A | 64 rows per pass, so the grid is read once. |
| `histogram_equalization` | 1.17 | 6.54 | 1.00 | 0.63 | B | One histogram per block, no update per pixel. Needs two passes over the image. |
| `rb_sor` | 1.00† | 11.5 | 1.00 | 0.45 | B | Same speed as CUDA, but both read twice the needed data. Doing several steps per pass should help. |
| `bitonic_sort` | none | 1114 | 1.00 | 0.03 | C (no ref) | Several sorting stages per pass. No reference uses the same network; radix sort is 3.7× faster. |
| `comet_int4_gemm` | 92.7 | 171 | 1.00 | 0.67 | C (weak ref) | The FP64 reference is 93× slower, so it proves little. L is 0.67. |
| `stencil_3d` | 1.94 | 176 | 1.00 | 0.57 | C (weak ref) | Slides through the planes. 1.9× faster than CUDA, but the audit still expects 1.4× to 1.6×. |
| `stencil_4d` | 2.02 | 995 | 1.00 | 0.56 | C (weak ref) | As `stencil_3d`: 2.0× faster than CUDA, audit expects 1.5× to 1.6×. |
| `vector_stencil_4d` | 3.44 | 139 | 1.00 | 0.48 | C (weak ref) | As `stencil_3d`: 3.4× faster than CUDA, audit expects 1.6× to 1.8×. |

### Tier 3: limited by Triton, provisional (4, as of 29 December 2026)

| Kernel | Gain | GPU | CPU | E | L | Why |
|---|---:|---:|---:|---:|---:|---|
| `smith_waterman` | 138× | 0.57 | 88.9 | 0.57 | 0.24 | CUDA keeps each tile in shared memory and uses DPX instructions. |
| `needleman_wunsch` | 152× | 0.56 | 48.8 | 0.56 | 0.23 | Same as `smith_waterman`. |
| `sptrsv_level` | 16× | 0.58 | – | 0.58 | 0.07 | Triton needs a global barrier for each of 2,367 levels. cuSPARSE is thought to avoid them. |
| `triangle_count` | 19× | 0.73 | 387 | 0.73 | 0.02 | CUDA caches the search in shared memory. |

### No tier (9)

| Verdict | Kernel | GPU | CPU | E | Why |
|---|---|---:|---:|---:|---|
| Unfinished | `force_lj` | 0.66 | 5.75 | 0.66 | CUDA skips pairs outside the cutoff radius. Triton could skip whole blocks (untried). |
| Unfinished | `lavamd` | 0.40 | 0.35 | 0.35 | Slower than Numba on the CPU. Padding and register spills; a flat particle loop is untried. |
| Unfinished | `distribution_search` | 54.6 | 0.17 | 0.17 | 54.6× faster than PyTorch, but slower than Numba (16.6 against 2.9 ms). Uses only 144 threads. |
| Unfinished | `mixed_precision_ir` | 0.02 | 0.64 | 0.02 | Unblocked LU with 12,000 launches. A blocked version is untried. Runs only at FP64. |
| Host-bound | `bfs` | 0.30 | 11492 | 0.30 | Wall time is 8.2× GPU time: launching costs more than computing. |
| Host-bound | `subset_sum` | 0.94 | 0.28 | 0.28 | 36 tiny launches for a 4 KB table (GPU time estimated). Slower than Numba. |
| Delegated | `eigh_generalized` | none | – | – | cuSOLVER does the main work, so this says nothing about Triton. |
| Delegated | `largest_eigenval` | none | – | – | cuSOLVER does the main work. |
| Unmeasured | `nqueens` | none | – | – | No XL result: autotuning took about 3 hours. |

### The three repeated measurements

Three kernels were close to a limit, so we ran each of them again in 6 separate jobs on 31 December 2026. We fixed the decision rule before we saw the numbers. All runs passed validation.

| Kernel | Triton | Compared with | Result: median (smallest to largest) | Limit | Before |
|---|---:|---:|---:|---:|---:|
| `gaussian` | 26.94 ms | 21.62 ms (cuSOLVER) | E = 0.803 (0.802 to 0.804) | 0.80 | 0.797 |
| `xsbench` | 1.806 ms | 1.644 ms (CUDA + CUB) | E = 0.910 (0.907 to 0.929) | 0.80 | 0.832 |
| `harris_corner` | 5.92 ms | 13.24 ms (simple Triton) | gain = 2.24× (2.23× to 2.26×) | 2× | 2.09× |

No range contains its limit, so none of the three is borderline. Only `gaussian` changed its class, from Unfinished to Tier 2. Its margin is just 0.3%, and the old value used times from different runs. The 6 jobs per kernel ran on at most two different cards of the same model, so another card could still give a slightly different value.

## 6. What to do next

1. **Time a simple parallel version** of the 28 kernels marked `*` and of the six text scans.
2. **Try the known improvements** for the four Unfinished kernels, and for `gaussian`, which only just fits.
3. **Test the Tier 3 cause.** Run the CUDA versions with and without shared memory, and with and without DPX.
4. **Decide about the 19 removed CUDA versions** (†). Put them back, or keep the note that their times cannot be rerun from the current code.
5. **Replace the weak references**, starting with PyTorch for `qe_addusxx_g` and `qe_newdxx_g`.

**About the data:** XL on the RTX 5060 Ti (`utf8_validate`: L), from the team's result tables, the evaluation of 27 December 2026 and the repeated measurements of 31 December 2026. The repeated jobs did not measure L, the CPU times, the NPP time or the simple versions of `gaussian` and `xsbench` again. CPU times come from an AMD EPYC 9654. Nine kernels have no Triton time in ms in these sources, so they were not compared with the CPU: `cloudsc_lu_solver`, `pathfinder`, `hmm_forward`, `ls3df_lda_xc_potential`, `gem`, `particle_drift_kick`, `warpx_boris_push`, `icon_edge_grad_w` and `icon_gather`. The two bounds for `hotspot` and `portfolio_optimization` were left out, because a better algorithm can read less data than they assume.
