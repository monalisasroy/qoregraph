# Using qoregraph

This is the practical companion to [README.md](../README.md) and [docs/algorithm.md](algorithm.md): every CLI command, every flag, every committed instance, and a worked script for each capability, so a fresh checkout can be exercised end to end without guessing at syntax. Every example on this page was run for real against this exact repository before being written down; nothing here is reconstructed from memory.

## Contents

- [Install and verify](#install-and-verify)
- [The CLI, command by command](#the-cli-command-by-command)
- [The committed problem instances](#the-committed-problem-instances)
- [Writing your own instance](#writing-your-own-instance)
- [Using the library directly](#using-the-library-directly)
- [A suggested first session](#a-suggested-first-session)
- [Known limits, stated plainly](#known-limits-stated-plainly)

## Install and verify

```
python3 --version
git clone https://github.com/monalisasroy/qoregraph.git
cd qoregraph
python3 -m pip install -e ".[dev]"
python3 -m pytest tests -q
```

The suite should end with every test passing, apart from the PI-GNN tests, which skip unless the optional `gnn` extra is installed. If pip refuses to install outside a virtual environment:

```
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -e ".[dev]"
```

`python3 run.py --help` prints the full command list and flag reference at any time; this document expands on it with worked examples and real output.

## The CLI, command by command

Every subcommand except `complexes` takes `--instance NAME [NAME...]`, resolved against `problems/` (or `--problems-dir PATH` for a different directory), or the literal name `all`.

### `reduce`: reduction only, no solver

```
python3 run.py reduce --instance all
```

```
cats_match_l: 424 sites, 370 left after reduction (12.7% removed)
cats_match_l_mwis: 424 sites, 376 left after reduction (11.3% removed)
cats_match_m: 162 sites, 147 left after reduction (9.3% removed)
cats_match_m_mwis: 162 sites, 149 left after reduction (8.0% removed)
cats_match_s: 73 sites, 64 left after reduction (12.3% removed)
cats_match_s_mwis: 73 sites, 65 left after reduction (11.0% removed)
cats_paths_l: 420 sites, 0 left after reduction (100.0% removed, solved by reduction alone)
cats_paths_l_mwis: 420 sites, 304 left after reduction (27.6% removed)
cats_paths_m: 163 sites, 0 left after reduction (100.0% removed, solved by reduction alone)
cats_paths_m_mwis: 163 sites, 149 left after reduction (8.6% removed)
cats_paths_s: 74 sites, 26 left after reduction (64.9% removed)
cats_paths_s_mwis: 74 sites, 59 left after reduction (20.3% removed)
cats_sched_l: 449 sites, 401 left after reduction (10.7% removed)
cats_sched_l_mwis: 449 sites, 407 left after reduction (9.4% removed)
cats_sched_m: 173 sites, 77 left after reduction (55.5% removed)
cats_sched_m_mwis: 173 sites, 99 left after reduction (42.8% removed)
cats_sched_s: 77 sites, 24 left after reduction (68.8% removed)
cats_sched_s_mwis: 77 sites, 31 left after reduction (59.7% removed)
dense_frustrated_maxis: 35 sites, 35 left after reduction (0.0% removed)
er_maxcl: 40 sites, 35 left after reduction (12.5% removed)
er_maxcut: maxcut is not reduced by default: the six reduction rules apply to independent sets, and the two Max-Cut rules (reduction/reduce_maxcut.py) run only under --pipeline maxcut-reduce
er_mwcl: 30 sites, 30 left after reduction (0.0% removed)
er_sparse_maxis: 60 sites, 38 left after reduction (36.7% removed)
er_sparse_mwis: 40 sites, 28 left after reduction (30.0% removed)
gridnet_n12_mu2_s1: maxcover has no reduction stage: the 6 independent-set reduction rules certify a vertex as forced only under an independence constraint, and coverage carries a budget constraint instead, so none of them apply; repair (reduction/repair.repair_to_budget) still runs after every solve, the way it does for the independent-set family
gridnet_n12_mu4_s2: maxcover has no reduction stage: the 6 independent-set reduction rules certify a vertex as forced only under an independence constraint, and coverage carries a budget constraint instead, so none of them apply; repair (reduction/repair.repair_to_budget) still runs after every solve, the way it does for the independent-set family
gridnet_n16_mu3_s1_w: maxcover has no reduction stage: the 6 independent-set reduction rules certify a vertex as forced only under an independence constraint, and coverage carries a budget constraint instead, so none of them apply; repair (reduction/repair.repair_to_budget) still runs after every solve, the way it does for the independent-set family
gridnet_n24_mu5_s1_w: maxcover has no reduction stage: the 6 independent-set reduction rules certify a vertex as forced only under an independence constraint, and coverage carries a budget constraint instead, so none of them apply; repair (reduction/repair.repair_to_budget) still runs after every solve, the way it does for the independent-set family
gridnet_n25_mu4_s1: maxcover has no reduction stage: the 6 independent-set reduction rules certify a vertex as forced only under an independence constraint, and coverage carries a budget constraint instead, so none of them apply; repair (reduction/repair.repair_to_budget) still runs after every solve, the way it does for the independent-set family
gridnet_n25_mu8_s2: maxcover has no reduction stage: the 6 independent-set reduction rules certify a vertex as forced only under an independence constraint, and coverage carries a budget constraint instead, so none of them apply; repair (reduction/repair.repair_to_budget) still runs after every solve, the way it does for the independent-set family
gridnet_n50_mu8_s1: maxcover has no reduction stage: the 6 independent-set reduction rules certify a vertex as forced only under an independence constraint, and coverage carries a budget constraint instead, so none of them apply; repair (reduction/repair.repair_to_budget) still runs after every solve, the way it does for the independent-set family
iea37_ex16_cs1: 317 sites, 273 left after reduction (13.9% removed)
iea37_ex16_w: 317 sites, 273 left after reduction (13.9% removed)
iea37_ex36_cs1: 749 sites, 661 left after reduction (11.7% removed)
iea37_ex36_w: 749 sites, 661 left after reduction (11.7% removed)
iea37_ex64_cs1: 1669 sites, 1573 left after reduction (5.8% removed)
iea37_ex64_w: 1669 sites, 1573 left after reduction (5.8% removed)
wflo_rect_10_u: 10 sites, 0 left after reduction (100.0% removed, solved by reduction alone)
wflo_rect_10_w: 10 sites, 0 left after reduction (100.0% removed, solved by reduction alone)
wflo_rect_160_u: 160 sites, 0 left after reduction (100.0% removed, solved by reduction alone)
wflo_rect_160_w: 160 sites, 0 left after reduction (100.0% removed, solved by reduction alone)
wflo_rect_20_u: 20 sites, 0 left after reduction (100.0% removed, solved by reduction alone)
wflo_rect_20_w: 20 sites, 0 left after reduction (100.0% removed, solved by reduction alone)
wflo_rect_320_u: 320 sites, 0 left after reduction (100.0% removed, solved by reduction alone)
wflo_rect_320_w: 320 sites, 0 left after reduction (100.0% removed, solved by reduction alone)
wflo_rect_40_u: 40 sites, 0 left after reduction (100.0% removed, solved by reduction alone)
wflo_rect_40_w: 40 sites, 0 left after reduction (100.0% removed, solved by reduction alone)
wflo_rect_80_u: 80 sites, 0 left after reduction (100.0% removed, solved by reduction alone)
wflo_rect_80_w: 80 sites, 0 left after reduction (100.0% removed, solved by reduction alone)
qoblib_aves_sparrow_social: 52 sites, 0 left after reduction (100.0% removed, solved by reduction alone)
qoblib_c125_9: 125 sites, 125 left after reduction (0.0% removed)
qoblib_chesapeake: 39 sites, 0 left after reduction (100.0% removed, solved by reduction alone)
qoblib_es60fst01: 123 sites, 0 left after reduction (100.0% removed, solved by reduction alone)
qoblib_es60fst02: 186 sites, 27 left after reduction (85.5% removed)
qoblib_es60fst03: 113 sites, 0 left after reduction (100.0% removed, solved by reduction alone)
qoblib_es60fst04: 162 sites, 25 left after reduction (84.6% removed)
qoblib_farm: 17 sites, 0 left after reduction (100.0% removed, solved by reduction alone)
qoblib_football: 35 sites, 0 left after reduction (100.0% removed, solved by reduction alone)
qoblib_insecta_ant_colony1_day38: 56 sites, 33 left after reduction (41.1% removed)
qoblib_karate: 34 sites, 0 left after reduction (100.0% removed, solved by reduction alone)
qoblib_mammalia_kangaroo_interactions: 17 sites, 0 left after reduction (100.0% removed, solved by reduction alone)
qoblib_sloane_1dc_128: 128 sites, 104 left after reduction (18.8% removed)
qoblib_sloane_1dc_64: 64 sites, 44 left after reduction (31.2% removed)
qoblib_sloane_1zc_128: 128 sites, 112 left after reduction (12.5% removed)
regular_maxcut: maxcut is not reduced by default: the six reduction rules apply to independent sets, and the two Max-Cut rules (reduction/reduce_maxcut.py) run only under --pipeline maxcut-reduce
regular_minvc: 50 sites, 50 left after reduction (0.0% removed)
small_kernel_maxis: 16 sites, 14 left after reduction (12.5% removed)
wflo_square_100_w: 100 sites, 0 left after reduction (100.0% removed, solved by reduction alone)
wflo_square_100_w_r2: 100 sites, 0 left after reduction (100.0% removed, solved by reduction alone)
```

Read this as a map of where reduction alone settles the problem: every Mosetti wind-farm grid and `qoblib_karate`, a social network, are resolved completely, and `qoblib_es60fst02` loses 85% of its 186 vertices before any solver runs. Dense or regular instances (`dense_frustrated_maxis`, `regular_minvc`, the DIMACS-family `qoblib_c125_9`) are not reduced at all, because none of the six rules finds a vertex it can settle there: no closed neighbourhood is contained in another, and the LP relaxation fixes no vertex ([docs/notes.md](notes.md)).

### `--solver`: the solver menu

Every command that solves takes `--solver NAME`, and every name on the menu in the README reaches the problem through the same dispatcher. `brute-force` tries every set of sites and is the reference on small problems; `qaoa-warm` starts QAOA from the LP relaxation of the problem:

```
python3 run.py solve-direct --instance wflo_rect_10_w --solver brute-force
python3 run.py solve-direct --instance wflo_rect_10_w --solver qaoa-warm
```

```
wflo_rect_10_w: mwis solve-direct (brute-force, no reduction) value=1555.2
wflo_rect_10_w: mwis solve-direct (qaoa-warm, no reduction) value=1368.534338
```

The exhaustive search reaches the optimum of this 10-site farm; warm-started QAOA at depth 1 reaches 88 percent of it. `brute-force` refuses a graph above 22 vertices, and a circuit solver refuses one above `--qubit-budget`.

### `solve-direct`: the classical solver with no reduction stage, the comparison point

```
python3 run.py solve-direct --instance er_sparse_maxis --solver greedy
python3 run.py solve-direct --instance er_sparse_maxis --solver highs
```

```
er_sparse_maxis: maxis solve-direct (greedy, no reduction) value=26.0
er_sparse_maxis: maxis solve-direct (highs, no reduction) value=26.0
```

Both solvers reach the same value here; that will not always be true (greedy is a heuristic, HiGHS is exact), and comparing this command's value against `run`'s is exactly how you would notice reduction changing the answer's quality, which it should never do, only the time it took to reach it. For a Max-Cut instance, `--solver` accepts the full Max-Cut backend set (`local-search`, `highs`, `vector-program`, `dwave-tabu`, `openjij-sa`, `openjij-sqa`, `pi-gnn`); `local-search` is the default and `vector-program` (a low-rank Goemans-Williamson-style relaxation) is the stronger classical bar:

```
python3 run.py solve-direct --instance er_maxcut --solver local-search
python3 run.py solve-direct --instance er_maxcut --solver vector-program
```
```
er_maxcut: maxcut solve-direct (local-search) value=36.0
er_maxcut: maxcut solve-direct (vector-program) value=39.0
```

`er_maxcut` is small enough for the exact engine, which confirms 39 is the true optimum; `vector-program` reaches it here, `local-search` does not.

### `run`: the full pipeline, writes a row to `results/run_log.tsv`

```
python3 run.py run --instance qoblib_karate
```

```
qoblib_karate: maxis value=20.0 (maximise) fraction_removed=1.0000 -> results/run_log.tsv
```

```
$ cat results/run_log.tsv
tag	problem	value	sense	fraction_removed	n_after_reduction	n_before_reduction	solver	seed	plan	reduced	t_reduce_s	t_solve_s	t_repair_s
maxis_qoblib_karate_karate_seed1_highs	maxis	20.0	max	1.0	0	34	highs	1	default	True	0.004453	0.000003	0.000011
```

`--output-dir PATH` redirects the log elsewhere; running the same instance again appends a second row rather than overwriting, so a sweep across seeds or solvers accumulates in 1 file. `--jobs N` solves N instances at a time in separate processes (`concurrent.futures.ProcessPoolExecutor`), default 1 (serial): each instance is fully independent, so this is parallelism, and `--jobs 4` was checked against `--jobs 1` and writes the same answers in the same rows, whatever N is, in every `run_log.tsv` column except the 3 wall-clock timing columns, which no 2 runs share. On a real multi-core machine this shortens a large `--instance all` sweep close to proportionally; on the single-core machine this was built and tested on (confirmed via `os.cpu_count()`), `--jobs 4` measured 18.6s against `--jobs 1`'s 17.3s on the full 24-instance benchmark, slightly slower, pure process-spawn overhead with no parallelism available to offset it.

### `benchmark`: `run` over every named instance, then prints the table and writes 2 figures

```
python3 run.py benchmark --instance all
```

Runs all 69 committed instances (about 35 seconds on 1 core) and ends by printing the full `run_log.tsv` table, tab-separated, ready to paste into a spreadsheet, then writes `results/figures/fraction_removed.png` and `results/figures/kernel_size.png` from the same results and prints both paths. Every real QOBLIB value matches its recorded best-known solution exactly, all 15: `sloane_1dc_64` gives 10, `es60fst02` gives 88, `aves_sparrow_social` gives 13, `karate` gives 20, `chesapeake` gives 17, `C125-9` gives 34, `es60fst01` gives 60, `es60fst03` gives 55, `es60fst04` gives 78, `farm` gives 10, `football` gives 16, `insecta_ant_colony1_day38` gives 6, `mammalia_kangaroo_interactions` gives 4, `sloane_1dc_128` gives 16, and `sloane_1zc_128` gives 18.

### `compare`: the ablation grid, every backend with and without reduction

```
python3 run.py compare --instance small_kernel_maxis er_sparse_mwis --seeds 5
```

```
instance                 problem  solver         arm       runs     median      iqr  t_median_s n_after_reduction
-----------------------------------------------------------------------------------------------------------------
small_kernel_maxis       maxis    greedy         reduce      1*        7.0      0.0      0.0045       14
small_kernel_maxis       maxis    greedy         noreduce    1*        7.0      0.0      0.0001       16
small_kernel_maxis       maxis    greedy-weight  reduce      1*        7.0      0.0      0.0030       14
small_kernel_maxis       maxis    greedy-weight  noreduce    1*        7.0      0.0      0.0001       16
small_kernel_maxis       maxis    highs          reduce      1*        7.0      0.0      0.0084       14
small_kernel_maxis       maxis    highs          noreduce    1*        7.0      0.0      0.0061       16
small_kernel_maxis       maxis    dwave-tabu     reduce       5        7.0      0.0      0.2141       14
small_kernel_maxis       maxis    dwave-tabu     noreduce     5        7.0      0.0      0.2109       16
small_kernel_maxis       maxis    openjij-sa     reduce       5        7.0      0.0      0.0070       14
small_kernel_maxis       maxis    openjij-sa     noreduce     5        7.0      0.0      0.0042       16
small_kernel_maxis       maxis    openjij-sqa    reduce       5        7.0      0.0      0.0199       14
small_kernel_maxis       maxis    openjij-sqa    noreduce     5        7.0      0.0      0.0257       16
small_kernel_maxis       maxis    paulicorr      reduce       5        7.0      0.0      4.5570       14
small_kernel_maxis       maxis    paulicorr      noreduce     5        7.0      0.0      3.4983       16
er_sparse_mwis           mwis     greedy         reduce      1*      110.0      0.0      0.0059       28
er_sparse_mwis           mwis     greedy         noreduce    1*      106.0      0.0      0.0002       40
er_sparse_mwis           mwis     greedy-weight  reduce      1*      130.0      0.0      0.0045       28
er_sparse_mwis           mwis     greedy-weight  noreduce    1*      130.0      0.0      0.0003       40
er_sparse_mwis           mwis     highs          reduce      1*      131.0      0.0      0.0177       28
er_sparse_mwis           mwis     highs          noreduce    1*      131.0      0.0      0.0130       40
er_sparse_mwis           mwis     dwave-tabu     reduce       5      131.0      0.0      0.2150       28
er_sparse_mwis           mwis     dwave-tabu     noreduce     5      131.0      0.0      0.2110       40
er_sparse_mwis           mwis     openjij-sa     reduce       5      131.0      0.0      0.0097       28
er_sparse_mwis           mwis     openjij-sa     noreduce     5      131.0      0.0      0.0079       40
er_sparse_mwis           mwis     openjij-sqa    reduce       5      131.0      0.0      0.0319       28
er_sparse_mwis           mwis     openjij-sqa    noreduce     5      131.0      0.0      0.0358       40
er_sparse_mwis           mwis     paulicorr      reduce       5      131.0      0.0      9.9588       28
er_sparse_mwis           mwis     paulicorr      noreduce     5      131.0      0.0     14.7725       40
* deterministic backend, run once by design; repeating it adds no information

log: results/matrix_log.tsv
figures: results/figures/matrix_value_small_kernel_maxis.png, results/figures/matrix_time_small_kernel_maxis.png, results/figures/matrix_value_er_sparse_mwis.png, results/figures/matrix_time_er_sparse_mwis.png
```

One command produces, per instance, the full grid of solver backend times plan (every plan registered for the instance's own engine, `qoregraph/plans.py`; the reduce-versus-not axis shown here for the independent-set family), every cell solved through the 1 shared dispatcher (`qoregraph.solvers.dispatch`) and the same repair stage the pipeline uses, so a difference between cells is a difference between methods, never between wirings. Stochastic backends run once per seed (`--seeds N`, default 5, seeds 1 through N) and aggregate as median and interquartile range; `greedy`, `greedy-weight`, and `highs` are deterministic, run once whatever N is, and are marked `1*` in the table so the single run reads as deterministic. `results/matrix_log.tsv` carries a `plan` column alongside this table's own `arm` label. The output above is the captured output of the command above it.

The table reads directly as the accounting the package exists for. On `small_kernel_maxis` every backend reaches the optimum 7 on both arms, and the reduce stage shrinks the instance from 16 to 14 vertices; on `er_sparse_mwis`, reduction narrows greedy's gap (106 to 110 of the 131 optimum) without closing it, while `greedy-weight` reaches 130 on both arms, short of the optimum for a different reason (its own ratio rule, not the reduce stage), and every annealing backend reaches the optimum on both arms at these sizes, with the arm changing only the wall-clock. The `t_median_s` column carries the total time; the per-stage split (reduce, solve, repair) is in `results/matrix_log.tsv`, 1 row per run, and in the per-instance stage-time figure.

Naming `qaoa` adds the budget-gated quantum backend, and the budget verdicts land in the output as data. Captured from the package (`python3 run.py compare --instance small_kernel_maxis er_sparse_maxis --solver highs qaoa --seeds 3`, default budget 16):

```
instance                 problem  solver         arm       runs     median      iqr  t_median_s n_after_reduction
--------------------------------------------------------------------------------------------------------
small_kernel_maxis       maxis    highs          reduce      1*        7.0      0.0      0.0125       14
small_kernel_maxis       maxis    highs          noreduce    1*        7.0      0.0      0.0066       16
small_kernel_maxis       maxis    qaoa           reduce       3        7.0      0.5      2.8054       14
small_kernel_maxis       maxis    qaoa           noreduce     3        5.0      0.0     15.5412       16
er_sparse_maxis          maxis    highs          reduce      1*       26.0      0.0      0.0307       38
er_sparse_maxis          maxis    highs          noreduce    1*       26.0      0.0      0.0305       60
* deterministic backend, run once by design; repeating it adds no information

skipped cells (backend refused the input; the sweep continued):
  er_sparse_maxis qaoa reduce: qaoa needs 38 qubits but the qubit budget is 16; the reduce stage left a kernel above budget for this instance. Raise --qubit-budget, or use a classical backend for it
  er_sparse_maxis qaoa noreduce: qaoa needs 60 qubits but the qubit budget is 16; the reduce stage left a kernel above budget for this instance. Raise --qubit-budget, or use a classical backend for it

log: results/matrix_log.tsv
figures: results/figures/matrix_value_small_kernel_maxis.png, results/figures/matrix_time_small_kernel_maxis.png, results/figures/matrix_value_er_sparse_maxis.png, results/figures/matrix_time_er_sparse_maxis.png
```

Three facts are in that table rather than in prose: depth-1 QAOA reaches the optimum 7 on the reduced 14-vertex kernel (median over 3 seeds) and 5 on the unreduced 16; reduction cuts its wall-clock about 5.5-fold (2.8 s against 15.5 s, the statevector cost doubling per vertex); and the instances whose kernels exceed the budget are refused with the numbers, recorded, and the sweep continues.

`--solver NAME [NAME...]` restricts or extends the backend set; the default is every backend a plain install provides (`greedy`, `greedy-weight`, `highs`, `dwave-tabu`, `openjij-sa`, `openjij-sqa`, `paulicorr` for the independent-set family; `local-search`, `vector-program`, `dwave-tabu`, `openjij-sa`, `openjij-sqa`, `paulicorr` for Max-Cut; `highs`, `dwave-tabu`, `openjij-sa`, `openjij-sqa`, `paulicorr` for `maxcover`, no greedy or PI-GNN baseline offered for that engine), so an unattended sweep never dies on the optional `pi-gnn` extra, which joins only when named explicitly. A Max-Cut instance runs the solver axis with the reduction arm fixed off, stated in the table and the figure title, because the package has no Max-Cut reduce stage; `maxcover` is the same, for a different underlying reason (`qoregraph.problems.classes`'s own `why_no_reduction` states why). Figures land beside the benchmark ones: `results/figures/matrix_value_<instance>.png` (median value by solver and arm, interquartile range as the error bar) and `results/figures/matrix_time_<instance>.png` (wall-clock seconds by stage, stacked).

### `maxcover`: budgeted maximum coverage, its own engine

A `maxcover` instance carries `budget` (at most that many vertices selected) alongside the usual fields, and reaches every backend `highs`, `dwave-tabu`, `openjij-sa`, `openjij-sqa`, `qaoa`, `qaoa-layerwise`, `adapt-qaoa`, `qaoa-mps`, and `paulicorr` support through the identical shared dispatcher the independent-set family and Max-Cut already use:

```
python3 run.py solve-direct --instance gridcover/gridnet_n25_mu4_s1 --solver highs
```

```
gridnet_n25_mu4_s1: maxcover solve-direct (highs, budget=6, no reduction) value=23.0
```

`23.0` is this instance's certified optimum ([problems/gridcover/PROVENANCE.md](../problems/gridcover/PROVENANCE.md)); `highs` runs the exact McCormick-linearised MILP directly, not a QUBO sample. `run` and `compare` work identically:

```
python3 run.py run --instance gridcover/gridnet_n25_mu4_s1
python3 run.py compare --instance gridcover/gridnet_n12_mu2_s1 --solver highs dwave-tabu --seeds 3
```

```
gridnet_n25_mu4_s1: maxcover value=23.0 (maximise) fraction_removed=0.0000 -> results/run_log.tsv

instance                 problem  solver         arm       runs     median      iqr  t_median_s n_after_reduction
-----------------------------------------------------------------------------------------------------------------
gridnet_n12_mu2_s1       maxcover highs          noreduce    1*       11.0      0.0      0.0154       12
gridnet_n12_mu2_s1       maxcover dwave-tabu     noreduce     3       11.0      0.0      0.2111       12
* deterministic backend, run once by design; repeating it adds no information

log: results/matrix_log.tsv
figures: results/figures/matrix_value_gridnet_n12_mu2_s1.png, results/figures/matrix_time_gridnet_n12_mu2_s1.png
```

`fraction_removed` is always `0.0000` and the matrix carries only the `noreduce` arm, for the same reason a Max-Cut instance does (no reduce stage), not a bug.

### `--split`: choosing the pre-processing strategy on `run` and `benchmark`

`--split rules` (the default; naming it explicitly reproduces the same result as omitting it) applies the six proved reduction rules before the solver, as every other command does. `--split communities` is a different route entirely (`qoregraph.preconditioning.subgraphs.divide_by_community`): Louvain-partition the graph, solve each community through the shared dispatcher, repair the union against the whole graph once. Independent-set family only (`maxcover` and Max-Cut both refuse it, for their own no-reduce-stage reason), and not yet written to `run_log.tsv` or plotted, printed only:

```
python3 run.py run --instance er_sparse_mwis --split communities --solver highs
python3 run.py run --instance er_sparse_mwis --solver highs
```

```
er_sparse_mwis: mwis split=communities (highs) value=124.0 feasible=True time=0.023s
er_sparse_mwis: mwis value=131.0 (maximise) fraction_removed=0.3000 -> results/run_log.tsv
```

`communities` reaches 124 against the `rules` route's 131 (the true optimum) on this instance; a Louvain partition is not an optimality-preserving decomposition the way the proved reduction rules are, and this gap, not a bug, is exactly why the route is offered as an alternative to try rather than a replacement.

### `check`: validate a proposed solution, independent of what produced it

```
python3 run.py check --instance regular_minvc --solution 2 3 4 9 10 13 15 19 21 23 24 25 26 27 29 30 31 35 36 37 38 41 42 44 45 46 47 48
```
```
regular_minvc: a valid vertex cover (feasible=True, maximal=None)
```
```
python3 run.py check --instance regular_minvc --solution 0 1 2
```
```
regular_minvc: not a vertex cover: some edge is uncovered (feasible=False, maximal=None)
```

`maximal` is only meaningful for MAXIS/MWIS/MAXCL/MWCL (a cover has a minimality notion instead, which `check` does not evaluate, since judging optimality is a different question from feasibility).

### `precondition`: the timing comparison on 1 instance's kernel

```
python3 run.py precondition --instance qoblib_karate --p 2
```
```
qoblib_karate: kernel is empty (bypass), nothing to precondition
```

Pick an instance with a real, small residual kernel instead:

```
python3 run.py precondition --instance small_kernel_maxis --p 2
```
```
small_kernel_maxis: n_after_reduction=14 preconditioned value=6.0 time=2.9014s (train=2.8749s corr=0.0181s) | un-preconditioned value=6.0 time=0.0088s | preconditioning_wins=False
```

reduces to the kernel, trains QAOA angles by CVaR, builds a correlator-informed warm start, anneals from it, and reports both that value and total time against a plain annealing run with the same sweep budget. As documented in the README and `docs/notes.md`, un-preconditioned wins on every instance tried in this environment, because exact QAOA simulation is itself exponential-time classical computation; this command reports whichever way it goes on the instance you name.

`--p N` sets the QAOA depth (default 2, per Recommendation 2's `p >= 2`). A kernel above `MAX_STATEVECTOR_N` (22) cannot be trained on at all, since CVaR training needs an exact statevector over the whole kernel and has no light-cone fallback the way single-qubit and pairwise correlators do; most committed instances are sized to demonstrate the reduce stage and so land above this cap after reduction, which is exactly why `small_kernel_maxis` above exists:

```
python3 run.py precondition --instance er_sparse_maxis --p 2
```
```
er_sparse_maxis: n_after_reduction=38 exceeds MAX_STATEVECTOR_N=22; angle training needs an exact statevector over the whole kernel (train.py has no light-cone route for CVaR itself, unlike the single-qubit and pairwise correlators precondition.py otherwise uses), so this instance is out of reach for this command as built. See docs/usage.md.
```

### `patch`: 1 sweep of sequential patch improvement over a decomposition

```
python3 run.py patch --instance er_sparse_maxis --decomposition louvain
python3 run.py patch --instance er_sparse_maxis --decomposition greedy-modularity
```
```
er_sparse_maxis: n_after_reduction=38 patches=5 (louvain) start_value=15.0 after_patch_value=15.0
er_sparse_maxis: n_after_reduction=38 patches=6 (greedy-modularity) start_value=15.0 after_patch_value=15.0
```

Starts from a greedy solution, decomposes the kernel into patches, and proposes a boundary-conditioned QAOA update per patch, accepting only if the global objective does not decrease (so `after_patch_value` is never below `start_value`; here greedy already found the optimum, so there was nothing to improve on). A patch larger than `MAX_STATEVECTOR_N` is skipped, not fatal to the rest of the sweep:

```
python3 run.py patch --instance qoblib_c125_9 --decomposition greedy-modularity
```
```
qoblib_c125_9: n_after_reduction=125 patches=6 (greedy-modularity) start_value=31.0 after_patch_value=31.0
```

(1 of those 6 communities is larger than the cap and was skipped internally; the other 5 still ran.)

### `circuit-cost`: the circuit budget, before any circuit is built

```
python3 run.py circuit-cost --instance small_kernel_maxis --p 1 2
```
```
small_kernel_maxis [full instance] p=1: qubits=16 edges=31 one_qubit_gates=48 two_qubit_gates=62 two_qubit_depth=14
small_kernel_maxis [full instance] p=2: qubits=16 edges=31 one_qubit_gates=80 two_qubit_gates=124 two_qubit_depth=28
small_kernel_maxis [kernel] p=1: qubits=14 edges=29 one_qubit_gates=42 two_qubit_gates=58 two_qubit_depth=14
small_kernel_maxis [kernel] p=2: qubits=14 edges=29 one_qubit_gates=70 two_qubit_gates=116 two_qubit_depth=28
```

Reports the qubit count, the gate counts, and a two-qubit depth bound (a greedy edge colouring of the graph, checked against Vizing's theorem in the test suite) for a QAOA circuit at each named `--p`, on both the full instance and, for the independent-set family, the reduced kernel, computed in closed form with no circuit built or simulated. `--backend N` checks the qubit count against a named backend directly:

```
python3 run.py circuit-cost --instance qoblib_c125_9 --p 2 --backend 27
```
```
qoblib_c125_9 [full instance] p=2: qubits=125 edges=787 one_qubit_gates=625 two_qubit_gates=3148 two_qubit_depth=88 fits_backend(27)=False
qoblib_c125_9 [kernel] p=2: qubits=125 edges=787 one_qubit_gates=625 two_qubit_gates=3148 two_qubit_depth=88 fits_backend(27)=False
```

`qoblib_c125_9` does not reduce at all (dense, reduction-resistant by design; see the `reduce` table above), so the full-instance and kernel rows agree here. The reported depth is un-routed: no SAT-based mapping or SWAP-strategy compilation against a real coupling map is implemented in the package (see [docs/notes.md](notes.md)), so a device with restricted qubit connectivity would need more rounds once routing is accounted for.

### `reformulation-gap`: the penalty-versus-profit gap, measured

```
python3 run.py reformulation-gap --instance small_kernel_maxis
python3 run.py reformulation-gap --instance er_sparse_mwis
```
```
small_kernel_maxis: n_after_reduction=14 optimum=6.0 | penalty ratio=1.0000 raw_feasible=True | profit ratio=1.0000 raw_feasible=True | gap(profit-penalty)=+0.0000
er_sparse_mwis: n_after_reduction=28 optimum=71.0 | penalty ratio=0.9296 raw_feasible=True | profit ratio=1.0000 raw_feasible=True | gap(profit-penalty)=+0.0704
```

Reduces to the kernel, anneals both the penalty QUBO and the profit QUBO under an identical sweep budget (`--sweeps N`, default 300) and seed, and reports each route's approximation ratio after repair against the kernel's true optimum (HiGHS, exact). `raw_feasible` states whether the annealed bitstring, decoded but not yet repaired, was already a valid independent set; on `er_sparse_mwis` the profit route reaches the optimum without repair and the penalty route reaches 0.93 of it under this budget, while on `small_kernel_maxis` both routes already reach the optimum. [docs/notes.md](notes.md) carries the full 9-instance comparison this pair of examples is drawn from: profit matches or beats penalty after repair on more instances than not, but needs repair far more often, and neither pattern is universal.

### `complexes`: protein-complex detection, no instance needed

```
python3 run.py complexes
python3 run.py complexes --n-complexes 3 --cutoff 0.6 --seed 9
```
```
synthetic PPI network: 53 proteins, 4 planted complexes (sizes [7, 6, 5, 5]), cutoff=0.7
detected: 7 proteins, value=7.0 -> best match Jaccard=1.000 against a planted complex of size 7
this is synthetic data; see docs/notes.md for why real STRING/CORUM/CYC2008 data is not used here

synthetic PPI network: 52 proteins, 3 planted complexes (sizes [8, 7, 7]), cutoff=0.6
detected: 8 proteins, value=8.0 -> best match Jaccard=1.000 against a planted complex of size 8
this is synthetic data; see docs/notes.md for why real STRING/CORUM/CYC2008 data is not used here
```

Generates a synthetic confidence-weighted protein network with planted complexes, thresholds it, detects the largest high-confidence clique, and reports how well it matches a planted complex. `--n-complexes N` (default 4), `--cutoff F` (default 0.7), `--seed N` (default 1). Every seed tried in `tests/test_complexes.py` (8 default-parameter seeds, 5 more with overlapping confidence ranges) recovers the largest planted complex exactly; this is not cherry-picked output.

## The committed problem instances

| Instance | Problem | Source | n | Notes |
|---|---|---|---|---|
| `er_sparse_maxis` | MAXIS | synthetic, Erdos-Renyi | 60 | reduces 37% |
| `er_sparse_mwis` | MWIS | synthetic, weighted | 40 | reduces 30% |
| `small_kernel_maxis` | MAXIS | synthetic, Erdos-Renyi | 16 | kernel 14, small enough for `precondition`/`patch` to run without hitting the cap |
| `dense_frustrated_maxis` | MAXIS | synthetic, dense | 35 | reduction-resistant by design |
| `er_maxcl` | MAXCL | synthetic, dense | 40 | solved via the sparse complement |
| `er_mwcl` | MWCL | synthetic, weighted, dense | 30 | |
| `er_maxcut` | Max-Cut | synthetic | 18 | small enough for the exact engine |
| `regular_maxcut` | Max-Cut | synthetic, 3-regular | 60 | past the exact cap; exercises local search |
| `regular_minvc` | MINVC | synthetic, 3-regular | 50 | reduction-resistant by design |
| `qoblib_sloane_1dc_64` | MAXIS | real QOBLIB | 64 | threshold-to-advance anchor, known MIS 10 |
| `qoblib_es60fst02` | MAXIS | real QOBLIB | 186 | threshold-to-advance anchor, known MIS 88 |
| `qoblib_aves_sparrow_social` | MAXIS | real QOBLIB | 52 | the Egger et al. QAOA anchor, known MIS 13 |
| `qoblib_karate` | MAXIS | real QOBLIB | 34 | known MIS 20; fully resolved by reduction alone |
| `qoblib_chesapeake` | MAXIS | real QOBLIB | 39 | known MIS 17; fully resolved by reduction alone since the high-degree rule was added |
| `qoblib_c125_9` | MAXIS | real QOBLIB (DIMACS-family) | 125 | known MIS 34; dense, reduction-resistant |
| `qoblib_es60fst01` | MAXIS | real QOBLIB | 123 | known MIS 60; fully resolved by reduction alone |
| `qoblib_es60fst03` | MAXIS | real QOBLIB | 113 | known MIS 55; fully resolved by reduction alone |
| `qoblib_es60fst04` | MAXIS | real QOBLIB | 162 | known MIS 78; reduces to a 25-vertex kernel |
| `qoblib_farm` | MAXIS | real QOBLIB | 17 | known MIS 10; fully resolved by reduction alone |
| `qoblib_football` | MAXIS | real QOBLIB | 35 | known MIS 16; fully resolved by reduction alone |
| `qoblib_insecta_ant_colony1_day38` | MAXIS | real QOBLIB | 56 | known MIS 6; dense (1134 edges), reduces to a 33-vertex kernel |
| `qoblib_mammalia_kangaroo_interactions` | MAXIS | real QOBLIB | 17 | known MIS 4; fully resolved by reduction alone |
| `qoblib_sloane_1dc_128` | MAXIS | real QOBLIB (OEIS A265032) | 128 | known MIS 16; dense, reduces to a 104-vertex kernel |
| `qoblib_sloane_1zc_128` | MAXIS | real QOBLIB (OEIS A265032) | 128 | known MIS 18; dense, reduces to a 112-vertex kernel |

The 15 `qoblib_*` instances are real data (CC BY 4.0, `problems/qoblib/PROVENANCE.md`), not synthetic; every recorded value above is checked in `tests/test_qoblib_instances.py`. 9 of them (`es60fst01`, `es60fst03`, `es60fst04`, `farm`, `football`, `insecta_ant_colony1_day38`, `mammalia_kangaroo_interactions`, `sloane_1dc_128`, `sloane_1zc_128`) were added to compare directly against Angara et al. (arXiv:2604.25162); see `docs/comparison_angara.md`. The other 9 instances are generated with a fixed seed, so they reproduce identically on any machine.

## Writing your own instance

A TOML file under `problems/`, or any directory passed via `--problems-dir`:

```toml
name = "my_instance"
problem = "maxis" # maxcut | maxis | mwis | minvc | maxcl | mwcl
generator = "erdos_renyi" # or random_regular, or file = "path/to/instance.gph"
                           # (a .npy file is read as a dense symmetric weighted
                           # adjacency matrix, validated at the boundary)
n = 50
p = 0.2 # random_regular takes d instead of p
seed = 1
weight_seed = 3 # optional: assigns synthetic node weight, for mwis/mwcl
reformulation = "penalty" # penalty | profit; recorded, used by precondition/patch.
                           # A maxcut instance rejects an explicit reformulation,
                           # with the reason: no reformulation layer exists for it.
solver = "highs" # any backend valid for the named problem, from the
                           # problem-class registry (problems/classes.py):
                           # greedy | highs | dwave-tabu | openjij-sa | openjij-sqa
                           # | pi-gnn | qaoa for the independent-set family
```

Which values are valid where is read from the problem-class registry, 1 declarative record per problem in `problems/classes.py` (sense, engine, backends, sweep defaults, whether reduction applies and why); the loader validates against the registry, so the allowed sets in an error message and the sets the pipeline runs cannot disagree. An unrecognised field is rejected by name with the allowed set listed alongside it, so a typo errors instead of silently defaulting; `tests/test_problems.py` exercises every rejection path if you want to see the exact messages.

## Using the library directly

Every CLI command is a thin wrapper over these calls; using them directly gives you the actual Python objects (vertex sets, `RunResult` dataclasses) rather than printed strings.

**The full pipeline, one call:**

```python
from qoregraph.problems.generators import erdos_renyi
from qoregraph.pipeline import solve

graph = erdos_renyi(n=60, p=0.08, seed=1)
result = solve(graph, problem="maxis", solver="highs")
print(result.value, result.fraction_removed, result.n_after_reduction)
# 26.0 0.3666666666666667 38
```

**Just the reduction, on a loaded real instance:**

```python
from qoregraph.reduction.reduce import reduce_independent_set
from qoregraph.problems.loaders import load_dimacs_graph

graph = load_dimacs_graph("problems/qoblib/es60fst02.gph")
result = reduce_independent_set(graph)
print(f"before={result.n_before_reduction} after={result.n_after_reduction} fraction_removed={result.fraction_removed:.4f}")
# before=186 after=27 fraction_removed=0.8548
```

**Both reformulation routes on the same graph, cross-checked against each other:**

```python
from qoregraph.reduction.reformulate import penalty_qubo, profit_cover_qubo
from qoregraph.problems.generators import erdos_renyi

g = erdos_renyi(8, 0.4, seed=1)
penalty = penalty_qubo(g)
profit = profit_cover_qubo(g)
# penalty.decode_independent_set(x) is the identity; profit.decode_independent_set(x)
# is the vertex complement, V minus x. See docs/algorithm.md for the derivation of both.
```

**Feasibility checking, independent of the solver:**

```python
from qoregraph.check import check_solution
from qoregraph.problems.generators import erdos_renyi

g = erdos_renyi(10, 0.3, seed=1)
result = check_solution(g, "maxis", {0, 2, 5})
print(result.feasible, result.maximal, result.message)
```

**Protein-complex detection, with the recorded evaluation metrics:**

```python
from qoregraph.tools.complexes import (
    generate_synthetic_ppi_network, reduce_complexes, score_modules_against_catalogue,
)

instance = generate_synthetic_ppi_network(n_complexes=4, seed=1)
result = reduce_complexes(instance.graph, cutoff=0.7)
score = score_modules_against_catalogue([result.solution], instance.complexes)
print(score) # recall, precision, f1, maximum_matching_ratio
```

**A real STRING file and a real CORUM catalogue, once you have them:**

```python
from qoregraph.tools.complexes import load_string_links, load_complex_catalogue, reduce_complexes

graph, id_map = load_string_links("9606.protein.links.v12.0.txt", threshold=700)
catalogue = load_complex_catalogue("corum_humanComplexes.txt", organism="Human")
result = reduce_complexes(graph, cutoff=700 / 1000)
detected_names = {id_map[v] for v in result.solution}
```

The STRING identifiers this returns are STRING's own namespace, not UniProt; map them with STRING's alias file before scoring against a UniProt-keyed catalogue like CORUM's, since `score_modules_against_catalogue` compares identifier sets directly and does not translate a namespace itself.

## A suggested first session

In order, each building on the last, using only what is already committed: the test suite, the reduction-fraction map, every value including the 15 exact QOBLIB matches, a guess scored by `check`, the preconditioning timing, patch improvement, the circuit budget with no circuit built, the penalty-versus-profit gap, and protein-complex detection with no setup.

```
python3 -m pytest tests -q
python3 run.py reduce --instance all
python3 run.py benchmark --instance all
python3 run.py check --instance qoblib_karate --solution 0 1 2 4 5 6 10 16
python3 run.py precondition --instance small_kernel_maxis --p 2
python3 run.py patch --instance small_kernel_maxis
python3 run.py circuit-cost --instance small_kernel_maxis --p 1 2
python3 run.py reformulation-gap --instance er_sparse_mwis
python3 run.py complexes
```

If every line runs, the checkout works end to end.

## Known limits, stated plainly

- **DIMACS second-challenge and BHOSLIB instances beyond `C125-9`** are in the same QOBLIB mirror under the same licence but not committed; several (`brock200-1`, `frb45-21-3`) are large and dense enough that an exact solve is not a quick step. Adding one is copying a `.gph` file and writing a TOML instance, not a rebuild.
- **`precondition` cannot train on a kernel above `MAX_STATEVECTOR_N` (22)**, and **`patch` skips any single community above the same cap**, because CVaR training needs an exact statevector over the whole system it is scoring and has no light-cone route the way pairwise correlators do. This is a real, unresolved limitation; both commands say so plainly when it applies.
- **The preconditioning timing threshold does not hold in the package.** Un-preconditioned annealing is faster in total time on every instance tried, because exact classical simulation of a quantum circuit is itself exponential-time computation. Meeting the threshold for real needs actual quantum hardware or an approximate simulation method; neither is what this version implements. `docs/notes.md` carries the full diagnosis.
- **No real STRING, CORUM, or CYC2008 data is included.** The loaders are real and fixture-tested; the data behind them is not included. Point `load_string_links` and `load_complex_catalogue` at real files once you have them, following the STRING/CORUM formats described in their own docstrings.
- **`circuit-cost`'s two-qubit depth is an un-routed floor, not a compiled circuit's depth on a real backend.** No SAT-based initial mapping or SWAP-strategy compilation against a coupling map is implemented in the package; a device with restricted qubit connectivity needs more rounds than the greedy-edge-colouring bound `circuit-cost` reports.
- **KaMIS, ReduMIS, and Gurobi, the classical bar the QOBLIB decathlon itself reports, are not run by the package.** Gurobi needs a licence, and KaMIS and ReduMIS are not on PyPI; `baselines.py` states this rather than silently comparing only against greedy and HiGHS.
- **`reformulation-gap`'s result depends on the annealing budget it is run with.** Measured directly on 9 committed instances at 300 sweeps, neither reformulation route wins consistently after repair; a different sweep budget, solver, or instance set could shift individual results, and `docs/notes.md` states the exact instance-by-instance numbers this finding rests on rather than a general ranking.
- **The package's own p = 1 warm-start construction does not reproduce Brady and Hadfield's classical-greedy equivalence in general.** It is a different construction (threshold-then-repair) from their specific decode order, measured against greedy directly to inherit their theorem; `docs/notes.md` carries the measurement.

### The Pauli-correlation-encoding comparison at equal qubit budget

```
python3 scripts/compare_paulicorr.py --budgets 4 8 12 16 --seeds 1 2 3
```

One CSV row per cell under `results/compare_paulicorr.csv` (instance, qubit budget, arm, seed, value, reference, ratio, feasibility, solve and repair seconds), over the 6 weighted wind-farm ladders, the 3 IEA37 sites (`iea37_ex16_w`, `iea37_ex36_w`, `iea37_ex64_w`), and 6 arms: `paulicorr` on the whole graph within the budget, `paulicorr` and `qaoa` through the community loop at the same budget, and `highs` and `greedy-weight` on the full graph. A cell a backend refuses is recorded as skip with its message. The run resumes from the CSV.
