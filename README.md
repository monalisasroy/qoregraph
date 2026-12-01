# qoregraph

[![CI](https://github.com/monalisasroy/qoregraph/actions/workflows/ci.yml/badge.svg)](https://github.com/monalisasroy/qoregraph/actions/workflows/ci.yml)

A solver for wind-farm layout and related graph optimisation problems, computing the best set of sites that respect a spacing rule (the maximum-weight independent set), together with minimum vertex cover, maximum clique, Max-Cut and budgeted maximum coverage. Before any solver runs, six proved reduction rules remove the sites whose choice is already fixed: on the Mosetti wind-farm grids they settle every site, and on the IEA Wind Task 37 sites they remove 5.8 to 13.9 percent of the candidates. What is left goes to a menu of classical solvers (exhaustive search, greedy, simulated annealing, tabu search, the HiGHS integer-programming solver) and emulated quantum circuits (QAOA, warm-started QAOA and four other variants), all through one dispatcher, so every answer can be compared with every other on the same problem and checked against the exact optimum.

![Turbine layouts on an 80-site wind-farm grid from QAOA, warm-start QAOA and simulated annealing on pieces of at most 16 sites, and from the reduction rules on the whole farm, for seeds 1, 2 and 3. A bar under each layout gives its power as a percentage of the optimum.](docs/assets/hero.gif)

## Install

You need git and Python 3.11 or later; Python comes preinstalled on most systems, and python.org has the installer otherwise. Clone the repository once and step into it; every command below is then a copy and paste from this directory:

    git clone https://github.com/monalisasroy/qoregraph.git
    cd qoregraph

First confirm the interpreter is new enough, because a too-old default fails with a message about setuptools rather than naming the real problem:

    python3 --version

If this prints less than 3.11, install a newer Python and use its versioned name, for example `python3.12`, in place of `python3` below. Then install the package with its test dependency and run the test suite:

    python3 -m pip install -e ".[dev]"
    python3 -m pytest tests -q

If pip refuses to install outside a virtual environment, create one and install inside it; this block is the whole procedure:

    python3 -m venv .venv
    source .venv/bin/activate
    python3 -m pip install --upgrade pip
    python3 -m pip install -e ".[dev]"
    python3 -m pytest tests -q

The environment stays active for the rest of the shell session; in a new session, reactivate it with `source .venv/bin/activate`. Two solvers need an optional extra: `qaoa-mps` needs TeNPy (`pip install -e ".[tn]"`) and `pi-gnn` needs PyTorch (`pip install -e ".[gnn]"`); their tests skip themselves without it.

## Running

A committed instance is run by name. This reduces a 20-site wind farm and shows how much of it the rules settle, then solves it:

    python3 run.py reduce --instance wflo_rect_20_w
    python3 run.py run --instance wflo_rect_20_w

This puts six solvers side by side on a 10-site farm, with and without reduction, over 3 seeds, and writes a table and two figures under `results/`:

    python3 run.py compare --instance wflo_rect_10_w --solver brute-force highs openjij-sa dwave-tabu qaoa qaoa-warm --seeds 3

The notebook [notebooks/qoregraph_walkthrough.ipynb](notebooks/qoregraph_walkthrough.ipynb) walks the same path in Python: a wind-farm site, its reduction, the whole solver menu on one farm, and an IEA37 site. [docs/usage.md](docs/usage.md) lists every command with its real output.

## The solver menu

Every solver is reached through `--solver NAME` on `solve-direct`, `run`, `benchmark` and `compare`, and through `solve(..., solver=NAME)` in Python. The independent-set family (independent set, vertex cover and clique) accepts every solver below except `local-search` and `vector-program`; Max-Cut accepts every solver except `greedy`, `greedy-weight` and `qaoa-warm`; coverage accepts `brute-force`, `highs`, the three annealing and tabu samplers, and the circuit solvers other than `qaoa-warm`.

Classical:

| Solver | What it does | When to use it |
|---|---|---|
| `brute-force` | Tries every set of sites | The reference on small problems; refuses more than 22 sites |
| `highs` | Exact integer programme (HiGHS), proves optimality | The exact answer at the sizes committed here |
| `greedy`, `greedy-weight` | Adds sites one at a time by degree, or by weight over degree | A fast lower bar |
| `openjij-sa` | Simulated annealing on the QUBO | A standard heuristic; stochastic, run over seeds |
| `dwave-tabu` | Tabu search on the QUBO | A local search that can leave local optima |
| `openjij-sqa` | Simulated quantum annealing (path-integral Monte Carlo) | A classical emulation of quantum annealing |
| `local-search`, `vector-program` | Max-Cut only: local search, and the Goemans-Williamson relaxation with rounding | Max-Cut baselines |

Quantum circuits, emulated on a classical computer:

| Solver | What it does | When to use it |
|---|---|---|
| `qaoa` | QAOA (Farhi, Goldstone, and Gutmann 2014): alternating problem and mixer layers, angles trained on the CVaR of the energy | The standard variational baseline |
| `qaoa-warm` | QAOA started from the LP relaxation of the problem instead of the uniform superposition (Egger, Mareček, and Woerner 2021) | To test whether a classical relaxation helps the circuit |
| `qaoa-layerwise` | QAOA trained one layer at a time | Deeper circuits with a cheaper training |
| `adapt-qaoa` | Grows its own mixer, choosing at each layer the operator with the largest energy gradient | When the standard mixer is a poor fit |
| `qaoa-mps` | QAOA emulated as a matrix-product state | More qubits than the statevector allows |
| `paulicorr` | Pauli correlation encoding: one variable per k-body correlation, on about m<sup>1/k</sup> qubits | Large problems on few qubits |

A circuit solver uses one qubit per site and refuses a problem above `--qubit-budget` (16 by default), which is where reduction matters: a site settled by the rules needs no qubit. `pi-gnn`, a physics-inspired graph neural network, is available with the `gnn` extra.

## The wind farm

Each candidate position is a vertex weighted by the power a turbine there would make, under the Jensen wake model on the Mosetti grid and the Gaussian wake model of the IEA Wind Task 37 case study. Two candidates closer than the minimum spacing share an edge, so a layout that respects the spacing is an independent set and the best layout is the maximum-weight independent set. The weights take each upwind site as occupied with a fixed probability, which makes them independent of the layout chosen; [docs/windfarm.md](docs/windfarm.md) gives the physics, this approximation, and the sources.

| Instances | Sites | What they are |
|---|---|---|
| `wflo_rect_10_u` to `wflo_rect_320_w` | 10 to 320 | The Mosetti grid (200 m cells, 40 m rotor) at six sizes, uniform (`_u`) and wake-weighted (`_w`) |
| `wflo_square_100_w`, `wflo_square_100_w_r2` | 100 | The 10 by 10 Mosetti grid, with the spacing rule at 1 and 2 cells |
| `iea37_ex16_w`, `iea37_ex36_w`, `iea37_ex64_w` | 317, 749, 1669 | The three IEA37 sites on a 130 m grid |
| `iea37_ex16_cs1`, `iea37_ex36_cs1`, `iea37_ex64_cs1` | 317, 749, 1669 | The same sites with the case study's turbine count (16, 36, 64) as a cap |

The animation shows `wflo_rect_80_w`. In the first three panels the sites are split into pieces of at most 16 sites, the qubit budget of the circuit solvers, by Louvain community detection; each piece is solved on its own, and the turbines that conflict where two pieces meet are removed (`--split communities`). In the fourth panel the reduction rules are applied to the whole farm. [docs/windfarm.md](docs/windfarm.md#solving-the-farm-in-pieces) gives the values over ten seeds and the code to repeat them.

## Other problems and instances

| Problem | Name | Solved as |
|---|---|---|
| Maximum independent set, weighted or not | `maxis`, `mwis` | itself |
| Minimum vertex cover, weighted or not | `minvc`, `mwvc` | the sites left out of an independent set |
| Maximum clique, weighted or not | `maxcl`, `mwcl` | an independent set of the complement graph |
| Max-Cut | `maxcut` | its own QUBO |
| Budgeted maximum coverage | `maxcover` | its own QUBO, at most `budget` sites |

69 instances are committed under `problems/`. Besides the wind farms, 15 come from QOBLIB (Koch et al., arXiv:2504.03832, CC BY 4.0) with their recorded best-known values, which the package reproduces exactly; 18 are combinatorial-auction instances (CATS); 7 are synthetic power-network graphs for coverage (`gridcover`); the rest are seeded random graphs. A run is described completely by one TOML file; [problems/README.md](problems/README.md) gives every field and how to supply a graph of your own as a DIMACS file or a `.npy` adjacency matrix. An unknown field is refused by name.

## Setting parameters

| Flag | Default | Meaning |
|---|---|---|
| `--instance NAME [...]` | | Committed instance names, or `all` |
| `--solver NAME [...]` | the instance's own | Any solver on the menu |
| `--no-reduce` | off | Skip the reduction rules |
| `--pipeline NAME` | set by the problem | A named combination of reduction and repair (`default`, `no-reduce`, `maxcut`, `maxcut-reduce`, `coverage`) |
| `--split rules\|communities` | `rules` | Reduce by the proved rules, or split the graph into Louvain communities and solve each |
| `--qubit-budget N` | 16 | Largest problem a circuit solver accepts |
| `--simulator numpy\|aer` | `numpy` | Circuit simulator: the package's own, or Qiskit Aer |
| `--seeds N` | 5 | Seeds per stochastic solver (`compare`) |
| `--jobs N` | 1 | Instances solved in parallel processes (`run`, `benchmark`) |
| `--output-dir PATH` | `results` | Where tables and figures are written |
| `--problems-dir PATH` | `problems` | Where instance names are looked up |

`python3 run.py --help` lists every command and flag.

## Worked example

```python
from qoregraph.pipeline import solve
from qoregraph.problems.instances import load_problem

site = load_problem("problems/mosetti/wflo_rect_20_w.toml").build_graph()
result = solve(site, problem="mwis", solver="highs")

print(result.value, result.fraction_removed, result.n_after_reduction)
```

`result.solution` is the chosen set of sites; `qoregraph.check.check_solution` checks any proposed answer independently of how it was produced.

## What it computes

For every run: the fraction of the problem removed by reduction, the number of sites left for the solver, the answer and its value, and the time spent reducing, solving and repairing, written as a tab-separated row. `compare` adds the median and interquartile range over seeds for every solver, with and without reduction, and two figures. Interpreting the numbers, fitting scaling laws and drawing conclusions are left to the reader; [docs/notes.md](docs/notes.md) records what the package does and does not show.

## Method

A run reduces the graph, solves what is left, repairs the answer to a feasible one, and maps it back to the original graph. The six reduction rules (domination, neighbourhood dominance, degree-2 folding, degree-2 triangle inclusion, the Nemhauser-Trotter LP rule and the high-degree rule) are each proved to keep at least one optimum; [docs/algorithm.md](docs/algorithm.md) gives every proof and the QUBO formulations. [docs/comparison_angara.md](docs/comparison_angara.md) compares the pipeline with the reduce-solve-repair workflow of Angara et al. (arXiv:2604.25162) instance by instance.

## Layout

    qoregraph/
    ├── README.md  LICENSE  CITATION.cff  CHANGELOG.md
    ├── pyproject.toml           package metadata and dependencies
    ├── run.py                   command-line entry point
    ├── problems/                committed instances (TOML) and their graph files
    ├── docs/                    usage, windfarm, algorithm, notes, comparison; the hero image
    ├── notebooks/               qoregraph_walkthrough.ipynb
    ├── scripts/                 longer comparisons, described in docs/usage.md
    ├── src/qoregraph/
    │   ├── pipeline.py          reduce, solve, repair, map back
    │   ├── problems/            the problem registry and the instance loader
    │   ├── reduction/           the reduction rules, the QUBO formulations, repair
    │   ├── solvers/             one module per solver, the shared dispatcher, the solver registry
    │   ├── quantum/             the Ising model and the circuit machinery
    │   ├── preconditioning/     preconditioning and patch improvement
    │   └── reporting/           logs, figures, palette
    ├── tests/                   one test file per module
    └── results/                 runtime output, never committed

## Note on cost

Reduction runs in seconds on every committed instance. Exhaustive search doubles in cost with every site and stops at 22. A circuit solver's emulation doubles in memory with every qubit, so the circuit solvers run on reduced problems or small sites; real quantum hardware is not part of this package.

## Status

Version 0.8.0. The commands, the flags and the names in the result of a run may still change before 1.0.0; [CHANGELOG.md](CHANGELOG.md) records each change. The suite runs on Python 3.11 to 3.13 in continuous integration.

## Licence and citation

Apache 2.0 ([LICENSE](LICENSE)); citation metadata in [CITATION.cff](CITATION.cff); the references behind the methods and instances are in [references.bib](references.bib).
