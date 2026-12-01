# qoregraph against Angara et al. (arXiv:2604.25162): a direct, instance-by-instance comparison

Angara et al., "Experimental Workflows for Combinatorial Optimization: Towards Quantum Advantage" (arXiv:2604.25162), is already cited in `references.bib` as `2026_angara_workflows`, the paper naming the 3-stage reduce-reformulate-repair pipeline template this package generalises, and the source (via its own reference [24]) for the Maximum Profit Cover formulation `reformulate.py`'s profit route implements. This document checks, directly and by instance name, how much of what that paper did this package now also does, closes 2 gaps that check found, and reports the resulting comparison, including where it does not favour this package.

## Contents

- [What this closes](#what-this-closes)
- [New QOBLIB instances added](#new-qoblib-instances-added)
- [The high-degree rule](#the-high-degree-rule)
- [Table II comparison: the full pipeline](#table-ii-comparison-the-full-pipeline)
- [Table I comparison: the recorded optimum](#table-i-comparison-the-recorded-optimum)
- [What this comparison does and does not show](#what-this-comparison-does-and-does-not-show)
- [What remains out of reach](#what-remains-out-of-reach)
- [Reproduction](#reproduction)

## What this closes

Checked against the paper's own Table I and Table II, 2 gaps stood out:

1. The paper's Table I names 9 QOBLIB instances beyond the 6 already committed here (`es60fst01`, `es60fst03`, `es60fst04`, `farm`, `football`, `insecta-ant-colony1-day38`, `mammalia-kangaroo-interactions`, `sloane_1dc_128`, `sloane_1zc_128`); none were committed to this package before this comparison.
2. The paper's own classical pre-processing (Section III.C) includes a high-degree rule (`[HDR]`) that `docs/notes.md` already named, before this comparison, as a rule not implemented for want of a working upper bound. The paper's own construction (a greedy upper bound, evoking the other rules during its own construction) supplied exactly that.

Both are closed below.

## New QOBLIB instances added

All 9 are already present in the same `ZIB-AOPT/QOBLIB` mirror this package's original 6 instances were fetched from (`07-independentset/instances/`), fetched via a sparse git checkout. Every recorded best-known value below was read from QOBLIB's own `solutions/*.opt.sol` files, then cross-checked against the paper's own "Opt" column: all 9 agree exactly.

| Instance | Vertices | Edges | Best known MIS |
|---|---|---|---|
| `es60fst01` | 123 | 159 | 60 |
| `es60fst03` | 113 | 142 | 55 |
| `es60fst04` | 162 | 238 | 78 |
| `farm` | 17 | 39 | 10 |
| `football` | 35 | 118 | 16 |
| `insecta-ant-colony1-day38` | 56 | 1134 | 6 |
| `mammalia-kangaroo-interactions` | 17 | 91 | 4 |
| `sloane_1dc_128` | 128 | 1471 | 16 |
| `sloane_1zc_128` | 128 | 1120 | 18 |

Full provenance is in `problems/qoblib/PROVENANCE.md`; `tests/test_qoblib_instances.py` checks qoregraph's own answer against every value in this table directly, and matches all 9 exactly, the same standard the original 6 were held to.

The paper's Table II also reports `bio-celegans`, `bio-diseasome`, `bio-yeast`, `ca-netscience`, `ia-email-univ`, `ia-enron-only`, `ia-fb-messages`, `ia-infect-dublin`, `ia-infect-hyper`, `inf-power`, and `rt-retweet`, sourced directly from the Network Data Repository rather than through QOBLIB. These graphs are not included, because the only mirror found for any of them is an unofficial, unlicensed repository whose correctness cannot be checked.

## The high-degree rule

Section III.C of the paper states the rule for a fixed decision-problem budget k ("when looking for a vertex cover of size at most k, every vertex u of degree larger than k must be included"), then builds k in practice as a greedy upper bound, re-evoking the paper's own pendant and degree-2 rules during that construction. `reduce.py`'s new `_apply_high_degree_rule` follows the same idea (a greedy upper bound, here `graph.number_of_nodes() - len(greedy_independent_set(graph))`, always valid since the complement of any independent set is a cover) but re-derives the correctness argument from scratch rather than citing it on trust, checked against `exact.py`'s bitmask reference on 300 random graphs: the rule fired on 82 of them, and on every 1 of those 82, the specific vertex it removed was independently confirmed absent from the true exact maximum independent set, not only checked at the level of the pipeline's final value. `docs/algorithm.md` carries the full derivation, and `references.bib` now credits Buss and Goldsmith (SIAM Journal on Computing 22(3), 1993, 560-572) for the classical kernelisation argument the rule follows, alongside Angara et al. for the specific greedy-upper-bound construction this implementation uses.

Isolated before and after, on the real instances it changes: `chesapeake` moves from a fully unresolved kernel (39 vertices, reduction fraction 0, worse than the paper's own 25-vertex residual for the same instance) to fully resolved by kernelisation alone (kernel 0); `mammalia-kangaroo-interactions` moves from a 12-vertex kernel to 8; `insecta-ant-colony1-day38` moves from 54 to 53. On every other instance in this comparison, the pre-existing 4 rules already matched or beat the paper's own residual size before this rule was added; the checks below make clear which credit belongs to which change.

## Table II comparison: the full pipeline

The paper's Table II is its fairest comparison point for this package: both are full, end-to-end pipelines (reduce, solve, repair to feasibility), not a solver considered in isolation. Every "paper" number below is transcribed directly from the paper's own MAXIS rows; every qoregraph number is measured from `reduce_independent_set` and `highs_max_independent_set` on the same committed `.gph` files, with `reconstruct_independent_set` unfolding the result back to the original graph exactly as any other qoregraph run does.

| Instance | \|V\|,\|E\| | paper Vsafe, G'(V,E) | qoregraph kernel, no HDR | qoregraph kernel, with HDR | qoregraph kernel, all six rules | paper \|Sol\|/known | qoregraph value/known |
|---|---|---|---|---|---|---|---|
| chesapeake | 39, 170 | 9, (25, 49) | (39, 170) | (0, 0) | (0, 0) | 17 / 17 | **17 / 17** |
| es60fst01 | 123, 159 | 44, (34, 46) | (0, 0) | (0, 0) | (0, 0) | 60 / 60 | **60 / 60** |
| es60fst02 | 186, 280 | 32, (124, 193) | (27, 46) | (27, 46) | (27, 46) | 79 / 88 | **88 / 88** |
| es60fst03 | 113, 142 | 18, (74, 98) | (8, 13) | (8, 13) | (0, 0) | 51 / 55 | **55 / 55** |
| es60fst04 | 162, 238 | 39, (85, 132) | (59, 98) | (59, 98) | (25, 42) | 73 / 78 | **78 / 78** |
| farm | 17, 39 | bypassed | (0, 0) | (0, 0) | (0, 0) | 10 / 10 | **10 / 10** |
| football | 35, 118 | bypassed | (0, 0) | (0, 0) | (0, 0) | 16 / 16 | **16 / 16** |
| insecta-ant-colony1-day38 | 56, 1134 | 2, (53, 1048) | (54, 1098) | (53, 1048) | (33, 390) | 6 / 6 | **6 / 6** |
| karate | 34, 78 | 13, (4, 4) | (0, 0) | (0, 0) | (0, 0) | 19 / 20 | **20 / 20** |
| mammalia-kangaroo-interactions | 17, 91 | 7, (8, 17) | (12, 55) | (8, 17) | (0, 0) | 4 / 4 | **4 / 4** |

qoregraph's own reduce-then-exact-solve pipeline reaches the recorded best-known value exactly on all 10 of 10 shared instances. The paper's own hybrid quantum-classical pipeline, including real IBM Quantum System One (`ibm_quebec`) hardware runs, reaches it on 6 of 10 (`chesapeake`, `es60fst01`, `farm`, `football`, `insecta-ant-colony1-day38`, `mammalia-kangaroo-interactions`), and falls short on the other 4 by modest margins: `es60fst02` (79/88, ratio 0.898), `es60fst03` (51/55, ratio 0.927), `es60fst04` (73/78, ratio 0.936), and `karate` (19/20, ratio 0.95, despite the paper's own residual there being only 4 vertices).

The column "all six rules" adds neighbourhood dominance (`docs/algorithm.md`) to the five rules of the column before it: 7 of the 10 instances are then resolved by reduction alone, `es60fst04` falls from 59 to 25 vertices and `insecta-ant-colony1-day38` from 53 to 33, and every value in the last column is unchanged. The paragraphs below describe the kernels of the five rules.

`es60fst03` is the sharpest single case: qoregraph's kernel here is 8 vertices, against the paper's own 74-vertex residual for the identical instance, a gap already present with the four rules of the column "no HDR" (the isolated before/after check above shows the high-degree rule made no further difference on this specific instance). What produces that gap is not established here, since the paper's own implementation was not available to inspect line by line; what is established is the measured outcome, on the instance both pipelines name.

## Table I comparison: the recorded optimum

Table I is a different, narrower measurement in the paper: QAOA considered on its own, explicitly with the pre-processing switched off, to isolate the solver's own behaviour from what classical reduction contributes. It is not the paper's own claimed best pipeline result (that is Table II), so a qoregraph number run through the full reduce-then-solve pipeline is not a like-for-like comparison to the paper's own "Best" and "Likely" columns here; it is included to confirm the recorded optimum values agree (they do, on all 11) and to show, on the same named instances, how much a strong reduction and exact solving still add over depth-1 QAOA without pre-processing.

| Instance | paper Opt | qoregraph greedy | qoregraph exact | paper best (p=1) | paper alpha_best |
|---|---|---|---|---|---|
| C125-9 | 34 | 31 | 34 | 28 | 0.82 |
| aves-sparrow-social | 13 | 13 | 13 | 13 | 1.00 |
| chesapeake | 17 | 17 | 17 | 16 | (0, 0) | 0.94 |
| es60fst01 | 60 | 60 | 60 | 56 | (0, 0) | 0.93 |
| farm | 10 | 10 | 10 | 10 | (0, 0) | 1.00 |
| insecta-ant-colony1-day38 | 6 | 6 | 6 | 5 | (33, 390) | 0.83 |
| karate | 20 | 20 | 20 | 20 | (0, 0) | 1.00 |
| mammalia-kangaroo-interactions | 4 | 4 | 4 | 4 | (0, 0) | 1.00 |
| sloane_1dc_128 | 16 | 15 | 16 | 12 | 0.75 |
| sloane_1dc_64 | 10 | 10 | 10 | 8 | 0.80 |
| sloane_1zc_128 | 18 | 16 | 18 | 17 | 0.94 |

qoregraph's greedy alone (no exact solve, no QAOA) already matches the recorded optimum on 9 of 11; the exact solver closes both remaining gaps (`C125-9`, `sloane_1dc_128`). This is exactly this package's own reason for keeping both a greedy and an exact solver rather than either alone.

### The p=1 QAOA metric, reproduced exactly

`es60fst03` and `mammalia-kangaroo-interactions` are the 2 instances here whose kernel under the five rules (8 vertices each; all six rules resolve both entirely) fits under `qaoa.py`'s own `MAX_STATEVECTOR_N` cap of 22, small enough for this package's own from-scratch QAOA simulator to reproduce the paper's own Table I metric exactly, rather than by sampling or on hardware:

| Instance | Rnd (p=0) expectation | p=1 trained expectation | p=1 mode ("Likely") profit | true kernel optimum |
|---|---|---|---|---|
| es60fst03 (kernel n=8) | 5.75 | 6.88 | **8.00** | 8.00 |
| mammalia-kangaroo-interactions (kernel n=8) | 8.75 | 8.88 | **11.00** | 11.00 |

Both computed via `qoregraph.quantum.train.train_angles` (CVaR-trained, alpha=0.25, COBYLA, the same training objective and optimiser as the preconditioning stage) on `qoregraph.reduction.reformulate.profit_qubo`, the exact same Maximum Profit Cover objective the paper's own `H_PC` (Eq. 2) is. On both instances, the trained p=1 circuit's single most probable outcome (the "Likely" column, exact here, not a hardware or shot estimate) is the kernel's true optimum, reached with no sampling noise and no hardware queue, because qoregraph's much stronger reduction leaves an 8-qubit residual problem where the paper's own pipeline, on these same 2 instances, was left with 74 and 8 qubits respectively (`es60fst03`, `mammalia-kangaroo-interactions`, Table II above) needing real hardware or a tensor-network simulator to attempt.

## What this comparison does and does not show

This is not a claim that classical methods make quantum computing unnecessary for this problem family in general, and it is not the comparison the paper itself makes: the paper's own external baseline (its Table II final column) is the best solution reported by the Network Data Repository's community contributors, generally mature classical heuristics, not an exact solver, and the paper's own stated goal is an instance-aware workflow and a practical guide to interpreting quantum optimisation output, not a claim to already beat exact classical methods at these sizes. What is shown, directly and reproducibly: at the specific vertex counts these QOBLIB and Network-Repository-derived instances present, after a sufficiently strong classical reduction (here, 5 rules to a fixpoint, closing the gap the paper's own Table II shows on 4 of 10 shared instances), the residual cores are still small enough for an open-source exact solver (HiGHS, via `scipy.optimize.milp`) to settle outright in seconds, with no hardware queue, no error mitigation, and no sampling noise to manage. Whether that remains true as instance sizes grow past what is committed here is an open, and stated, question, not one this comparison answers either way.

## What remains out of reach

Stated here rather than left implicit: this comparison does not include the paper's own Network-Repository-only instances (see above), does not run on real quantum hardware (this package has never claimed to), and does not attempt the paper's own multi-layer (up to p=8) trained circuits on the larger, unreduced synthetic instances the paper's Section V explores in isolation from pre-processing; `qaoa.py`'s own exact simulation cost (exponential in qubit count by construction, already the subject of the preconditioning-timing finding in `docs/notes.md`) is the same reason a full reproduction of that section is not attempted here.

## Reproduction

`phase_study/compare_angara.py` (kept alongside this document, not inside the package itself, since it is a 1-off comparison script rather than a repeatable library capability) regenerates every number in the 2 comparison tables above directly from the committed `.gph` files. The p=1 QAOA reproduction was run as a short interactive script using `qoregraph.quantum.train.train_angles` and `qoregraph.quantum.qaoa.gate_statevector` directly; both are already-tested library functions, not new code written for this comparison.
