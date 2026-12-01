# Provenance: IEA Wind Task 37 case-study sites as WFLO-MWIS

Generated 25 August 2026 by `generate_iea37.py` in this directory, from the Task 37 case-study sources copied beside it: `iea37-windrose.yaml` (16 direction bins of 22.5 degrees from north, frequencies 0.025, 0.024, 0.029, 0.036, 0.063, 0.065, 0.100, 0.122, 0.063, 0.038, 0.039, 0.083, 0.213, 0.046, 0.032, 0.022, free-stream 9.8 m/s in every bin), `iea37-335mw.yaml` (the 3.35 MW onshore reference turbine: D = 130 m, hub 110 m, cut-in 4 m/s, rated 9.8 m/s, cut-out 25 m/s), and `iea37-wakemodel.pdf` (the simplified Bastankhah Gaussian deficit, CT = 8/9, ky = 0.0324555, and the cubic power curve). The three files were fetched from github.com/byuflowlab/iea37-wflo-casestudies, branch master, directory cs1-2, on 25 August 2026; the site radii 1300, 2000, and 3000 m were read from the outermost turbine rings of the case-study layout files iea37-ex16.yaml, iea37-ex36.yaml, and iea37-ex64.yaml in the same directory. Task 37 home: https://iea-wind.org/task37/ (read 25 August 2026).

Modelling choices, this module's own and stated in its docstring: candidates on a 130 m grid (1 rotor diameter) from the site centre, clipped to the circle; conflicts between candidates closer than the case study's 2 D minimum spacing, which on this grid is the King's neighbourhood; weights the expected annual power of a turbine at the candidate under the rose, with every other candidate upstream occupied independently with probability equal to the site's turbine count over its candidate count (16/317, 36/749, 64/1669, the Mosetti ladder's rule applied to each site; the ladder's own 0.3 saturates the linear expectation to zero weight here, measured), deficits combined by linear superposition as in the Mosetti ladder, in kW. The 24 August 2026 wind-farm deck prints 744 candidates for the 36-turbine site; this grid gives 749, so the deck's count came from a different grid origin or clipping rule and the deck changes to what the file says.

All optima below are HiGHS on the full graph, proved optimal, wall-clock as printed.

| instance | site radius | n | m | density | weighted | certified optimum (kW) | optimum size | HiGHS s |
|---|---|---|---|---|---|---|---|---|
| `iea37_ex16_w` | 1300 m | 317 | 1168 | 0.0233 | True | 156448.498 | 86 | 0.1 |
| `iea37_ex36_w` | 2000 m | 749 | 2848 | 0.0102 | True | 287854.506 | 196 | 0.6 |
| `iea37_ex64_w` | 3000 m | 1669 | 6452 | 0.0046 | True | 608189.984 | 430 | 2.1 |

**Budget-constrained variants.** `iea37_ex{16,36,64}_w` above are unconstrained `mwis`: HiGHS's own certified optimum places 86, 196, and 430 turbines respectively, maximising total weighted power with no cap on count. The published IEA37 benchmark (Baker, Stanley, Thomas, Ning, and Dykes, NREL/CP-5000-72935) fixes exactly 16, 36, and 64 turbines and optimises continuous placement of that fixed count, a different optimisation problem on the same site, not a lower-fidelity version of the same one. `iea37_ex{16,36,64}_cs1` reference the identical `.gph` and `.weights.txt` files as their `_w` counterparts (same conflict graph, same candidate weights) but declare `budget = 16`, `36`, `64` respectively, matching the published case studies' own turbine counts exactly, so a genuine external comparison becomes possible.

`highs_max_independent_set(graph, budget=...)` (`solvers/baselines.py`) solves the budget-constrained problem exactly, 1 added MILP row on top of the same formulation the unconstrained figures above already use; every other solver on this engine solves the unconstrained problem as before and is repaired to budget afterward (`reduction.repair.repair_to_independent_set_with_budget`), since none of them has a budget-aware route of its own. Certified via the actual CLI (`run.py solve-direct --solver highs`), cross-checked against a standalone exact-MILP script built before the package change and matching to the reported precision:

| instance | budget | certified optimum (kW) |
|---|---|---|
| `iea37_ex16_cs1` | 16 | 39070.179755 |
| `iea37_ex36_cs1` | 36 | 78042.213235 |
| `iea37_ex64_cs1` | 64 | 138209.972953 |

Converted to an annual-energy equivalent (expected power x 8760 hours, the standard order-of-magnitude move for this comparison, coarser than the official evaluator's own time-resolved simulation) and checked against the published CS1 AEP: 342.255 GWh against 418.9244 GWh (81.7 percent), 683.650 GWh against 863.6763 GWh (79.2 percent), 1210.719 GWh against 1513.3111 GWh (80.0 percent). Consistent across all 3 site sizes, not a random scatter; the gap's most likely sources, named as candidates rather than proven individually, are the discrete King's-graph candidate grid against the published benchmark's continuous placement, this module's own linear-superposition wake approximation against the official evaluator's fuller model, and the "expected occupancy" probabilistic weighting described above against a wake calculation on 1 fixed, realised layout.
