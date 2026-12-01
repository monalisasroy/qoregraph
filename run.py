#!/usr/bin/env python3
"""Command-line entry point over the qoregraph library.

The library holds the logic; this file resolves parameters and
dispatches. Named problem instances live in problems/ at the repository
root; every instance names its own problem label, solver, and
reformulation, so a subcommand mostly just needs which instance to run.

Usage:
 python3 run.py reduce --instance NAME [NAME...]
 python3 run.py solve-direct --instance NAME [NAME...] [--solver NAME] [--dcqo-backend statevector|mps] [--simulator numpy|aer] [--dcqo-method local_y|full_yz|uniform_exact] [--mps-bond-dimension N|none]
 python3 run.py run --instance NAME [NAME...] [--solver NAME] [--dcqo-backend statevector|mps] [--simulator numpy|aer] [--dcqo-method local_y|full_yz|uniform_exact] [--mps-bond-dimension N|none] [--split rules|communities] [--no-reduce | --pipeline NAME] [--output-dir PATH] [--jobs N]
 python3 run.py benchmark --instance NAME [NAME...] [--solver NAME] [--dcqo-backend statevector|mps] [--simulator numpy|aer] [--dcqo-method local_y|full_yz|uniform_exact] [--mps-bond-dimension N|none] [--split rules|communities] [--no-reduce | --pipeline NAME] [--output-dir PATH] [--jobs N]
 python3 run.py compare --instance NAME [NAME...] [--solver NAME...] [--seeds N] [--qubit-budget N] [--output-dir PATH]
 python3 run.py check --instance NAME --solution V [V...]
 python3 run.py precondition --instance NAME [NAME...] [--p N]
 python3 run.py patch --instance NAME [NAME...] [--decomposition louvain|greedy-modularity|light-cone]
 python3 run.py circuit-cost --instance NAME [NAME...] [--p N...] [--backend N]
 python3 run.py reformulation-gap --instance NAME [NAME...] [--sweeps N]
 python3 run.py maxcut-precondition --instance NAME [NAME...] [--p N] [--sweeps N] [--seed N]
 python3 run.py quantum-walk --instance NAME [NAME...] [--p N]
 python3 run.py complexes [--n-complexes N] [--cutoff F] [--seed N]

Subcommands:
 reduce Kernelisation only: safe-set size, kernel size, reduction
              fraction, and a bypass flag when the kernel is empty. No
              solver runs.
 solve-direct The classical solver run directly on the built graph, with
              no reduction stage, the comparison point "run" is measured
              against. --solver overrides the instance's own solver.
 run The full pipeline: reduce, solve the kernel, repair,
              reconstruct. Writes 1 row to <output-dir>/run_log.tsv per
              instance, with per-stage wall-clock time in its own
              columns. --solver overrides the instance's own solver
              with any backend; --no-reduce skips the reduction
              stage (the ablation arm the compare command runs), or
              name the combination directly with --pipeline (qoregraph.plans;
              "default", "no-reduce", or "maxcut"), which takes
              precedence over --no-reduce and is refused if the named
              pipeline is not valid for the instance's own problem.
 benchmark run over every named instance (or "all"), then prints the
              resolved run log as a table and writes 2 figures,
              <output-dir>/figures/fraction_removed.png and
              kernel_size.png, from the same results. Takes the same
              --solver, --no-reduce, and --pipeline overrides as run.
 compare The ablation matrix: every named solver backend, over every
              pipeline valid for the instance's own problem (qoregraph.plans;
              the reduce-versus-not axis for the independent-set
              family, the single "maxcut" pipeline for Max-Cut), over a
              seed sweep, on every named instance, all through the 1
              shared dispatcher, so no backend is treated unevenly by
              wiring. Stochastic backends run once per seed and
              aggregate as median and interquartile range; greedy and
              highs are deterministic and run once, marked as such in
              the printed table. Writes <output-dir>/matrix_log.tsv
              (1 row per run, including which pipeline it used) and, per
              instance, figures/matrix_value_<name>.png (median value
              by solver and arm) and figures/matrix_time_<name>.png
              (wall-clock seconds by stage). Default solvers are every
              backend a plain install provides (pi-gnn needs the
              optional gnn extra, so it joins only when named
              explicitly); Max-Cut instances run the solver axis with
              a single arm, since only 1 pipeline is registered for that
              engine.
 check Validate a proposed solution against 1 instance's problem.
 precondition
              Reduce to the kernel, then run the 
              preconditioned-versus-un-preconditioned annealing
              comparison (qoregraph.preconditioning.benchmark) on it, reporting both
              conditions' value and total time. As documented in
              docs/notes.md, un-preconditioned wins on every instance
              tried in this environment; this command reports whichever
              way it goes on the named instance. Not implemented for
              maxcut or maxcover.
 patch     Reduce to the kernel, then run 1 sweep of
              sequential patch improvement (qoregraph.preconditioning.patch) over it from
              a greedy starting point, reporting the objective before
              and after. --decomposition chooses the patch family:
              louvain and greedy-modularity partition the vertex set;
              light-cone (the "edge_union" family) gives 1 overlapping
              patch per edge instead (qoregraph.preconditioning.patch.light_cone_patches).
              Not implemented for maxcut or maxcover.
 circuit-cost The circuit budget (qubits, one- and two-qubit gate
              counts, and an un-routed two-qubit depth bound) a QAOA
              circuit at each named depth would need, computed in
              closed form (qoregraph.quantum.budget), before any circuit is
              built. Reported on both the full instance and, for the
              independent-set family, the reduced kernel, since the
              kernel is the object any quantum stage in the package
              touches; coverage has no reduce stage, so only "full
              instance" is reported, measured against the actual
              coverage_qubo (its penalty couples every vertex pair, not
              only graph edges) rather than the sparse graph itself.
              --backend N checks the qubit count
              against a named backend's qubit budget.
 reformulation-gap
              Reduce to the kernel, anneal both the penalty
              and the profit QUBO (qoregraph.reduction.reformulate) under an
              identical sweep budget, and report each route's
              approximation ratio after repair, and the gap between
              them, measured (qoregraph.reduction.reformulation_gap).
              Not implemented for maxcut, which has no reformulation
              layer, or maxcover, which has no reduce stage.
 maxcut-precondition
              Max-Cut only: compares 4 methods on the same instance,
              same seed: local_search and vector_program (the existing
              classical baselines), community_warm_start (Louvain
              coarsen-solve-lift-refine, qoregraph.solvers.maxcut.
              community_warm_start_max_cut), and correlation_precondition
              (Dupont, Oberoi, and Sundar's quantum preconditioning,
              arXiv:2502.18570, via light-cone correlators, qoregraph.
              maxcut.correlation_matrix_precondition_max_cut). Every
              value is the cut evaluated on the ORIGINAL instance
              weights. See docs/notes.md for a measured
              account of when community_warm_start does and does not
              help on this package's own synthetic instances.
 quantum-walk
              Compares the standard QAOA mixer (itself a continuous-
              time quantum walk on the hypercube of bitstrings) against
              the Grover mixer (a continuous-time quantum walk on the
              complete graph of bitstrings instead, qoregraph.quantum.qaoa.
              grover_mixer_gate_statevector), same angles, same kernel,
              both computed exactly. Reports each mixer's expectation
              value and most-probable-outcome value. Falls back to the
              full instance for maxcut (no reduce stage) and the kernel
              otherwise, skipping an instance too large for an exact
              statevector either way. Not implemented for maxcover,
              which has no reduce stage and no reformulate() route.
 complexes Generate a synthetic confidence-weighted PPI
              network with planted complexes, threshold it, detect the
              largest high-confidence clique, and report recovery
              against the planted ground truth. No instance needed;
              every parameter has a default. See docs/notes.md for why
              this is synthetic rather than real STRING/CORUM/CYC2008
              data.

Problem instances:
 python3 run.py run --instance er_small
 python3 run.py run --instance all

Flags:
 --instance NAME [...] 1 or more instance names under problems/, or "all"
 --problems-dir PATH directory instance names resolve against (default: problems)
 --solver NAME [...] overrides the instance's own solver, on solve-direct, run,
                           benchmark, and compare alike (compare takes 1 or more
                           names; the others take 1). Independent-set family:
                           greedy|greedy-weight|highs|dwave-tabu|openjij-sa|
                           openjij-sqa|pi-gnn|qaoa|qaoa-layerwise|qaoa-mps|
                           dcqo|adapt-qaoa|paulicorr. Max-Cut:
                           local-search|highs|vector-program|dwave-tabu|
                           openjij-sa|openjij-sqa|pi-gnn|qaoa|qaoa-layerwise|
                           qaoa-mps|dcqo|adapt-qaoa|paulicorr. Coverage
                           (qoregraph.solvers.dispatch.COVERAGE_SOLVERS):
                           highs|dwave-tabu|openjij-sa|openjij-sqa|qaoa|
                           qaoa-layerwise|qaoa-mps|dcqo|adapt-qaoa|paulicorr;
                           no greedy or pi-gnn baseline for this engine (a
                           stated scope decision, solvers/dispatch.py's own
                           solve_coverage docstring states why). greedy-weight
                           is the same greedy construction ordered by vertex
                           weight instead of degree; the independent-set
                           family only, since Max-Cut and coverage have no
                           weight-ordered greedy of their own. qaoa-layerwise
                           is the same qaoa circuit and backend, trained
                           1 layer at a time (each new layer's angles fixed
                           from the previous layers' trained result) rather
                           than jointly; useful as a cheaper, greedier
                           training comparison, not a different circuit.
                           dwave-tabu is D-Wave's
                           tabu search (dwave-samplers); openjij-sa and
                           openjij-sqa are OpenJij's classical and simulated-
                           quantum annealing samplers respectively; pi-gnn is
                           Schuetz, Brubaker, and Katzgraber's physics-inspired
                           graph neural network (an unsupervised, per-instance
                           ML baseline; needs the optional "gnn" extra, pip
                           install -e ".[gnn]", not installed by default).
                           vector-program is Max-Cut only, a low-rank relaxation
                           of the cut objective with no independent-set analogue
                           implemented in this version. qaoa-mps is the same
                           QAOA circuit emulated as a TeNPy matrix-product
                           state, expectation-trained, decoded by sampling
                           (needs the optional "tn" extra, pip install -e
                           ".[tn]", not installed by default). paulicorr is
                           Pauli correlation encoding (Sciorilli et al., Nat.
                           Commun. 16, 476, 2025): 1 k-body Pauli correlation
                           per variable on about m^(1/k) qubits, so every
                           committed instance fits the default budget without
                           reduction; brickwork circuit trained by Adam on the
                           tanh-relaxed QUBO, best over an alpha sweep and 10
                           starts, the paper's single-flip pass on the read-out
                           (runs on the base install; jax is a core dependency,
                           not an extra). dcqo is a
                           Trotterised counterdiabatic anneal built as a real
                           qiskit.QuantumCircuit and run on Qiskit Aer (a core
                           dependency, always installed); --dcqo-backend
                           chooses which Aer simulation method it runs on.
 --simulator NAME numpy (default) or aer: the simulator for
                           qaoa, qaoa-layerwise, adapt-qaoa, and qaoa-mps;
                           ignored by every other solver, including dcqo,
                           which always runs on Aer regardless (--dcqo-backend
                           chooses which Aer method) and has no numpy route to
                           choose between. For qaoa-mps specifically, "numpy"
                           means TeNPy (this backend's own original and only
                           engine before this parameter existed, and its own
                           reason for staying the default), and "aer" means
                           Qiskit Aer's own MPS-backed Estimator; every other
                           backend's "numpy" and "aer" mean exactly what they
                           say. Same reach as --dcqo-backend: solve-direct, run,
                           benchmark, and --split communities; not compare (a
                           stated gap, not an oversight: qoregraph.matrix.
                           run_matrix, the solve layer of compare, does not yet
                           carry --dcqo-backend, --simulator, or --dcqo-method
                           either).
 --dcqo-method NAME local_y (default), full_yz, or uniform_exact:
                           --solver dcqo's counterdiabatic ansatz
                           (qoregraph.quantum.dcqo.CDMethod); ignored by every
                           other solver. Same reach as --simulator.
 --mps-bond-dimension N|none  8 (default), any other positive integer, or
                           "none" for Aer's own uncapped behaviour: --solver
                           dcqo's --dcqo-backend mps simulation fidelity cap
                           (qoregraph.parameters.DCQO_MPS_BOND_DIMENSION);
                           ignored by every other solver and by dcqo itself
                           under --dcqo-backend statevector. "none" was the
                           default through version 0.4.1, on the reasoning
                           that a fixed cap is an accuracy claim rather than
                           a setting; swept afterwards against 8, 16, 32, and
                           64 on 5 committed instances (2 coverage, 3
                           independent-set, n from 16 to 73), where "none"
                           was never the fastest or the most accurate result
                           on any of the 5 and hung past 75 seconds on 3 of
                           the 5, while 8 was the fastest result on every 1
                           of the 5 and tied or outright best on quality on
                           every 1 of the 5. "none" stays reachable by name for a
                           caller with reason to want the old behaviour.
 --dcqo-backend NAME statevector (default) or mps: --solver dcqo's Aer
                           simulation method. statevector runs
                           AerSimulator(method="statevector") and decodes the
                           best-of-top-k basis state from the dense amplitudes
                           (subject to the same 22-qubit emulation cap as qaoa).
                           mps runs AerSimulator(method="matrix_product_state")
                           with measurement and shots, decoding the best-of-
                           top-k sampled bitstring instead, so no dense state
                           is ever materialised; ignored by every other solver.
 --split NAME rules (default) or communities, run and
                           benchmark only. rules is the existing
                           pipeline unchanged (the six reduction rules, via
                           --no-reduce/--pipeline). communities is a different
                           route (qoregraph.preconditioning.subgraphs.
                           divide_by_community): Louvain-partition the graph,
                           solve each community's own induced subgraph through
                           the shared dispatcher, repair the union against the
                           full graph once. Independent-set family only; not
                           yet written to run_log.tsv or plotted, printed only
                           (see _run_and_log's own docstring).
 --no-reduce skip the reduction stage (run and benchmark;
                           independent-set family). The solver sees the full
                           graph, the ablation arm compare runs automatically
 --pipeline NAME run or benchmark with a named pipeline (qoregraph.plans)
                           directly ("default", "no-reduce", or "maxcut"),
                           taking precedence over --no-reduce; refused if the
                           named pipeline is not valid for the instance's own
                           problem (compare always sweeps every pipeline valid
                           for each instance and takes no --pipeline flag)
 --seeds N seed-sweep size for stochastic backends (compare only,
                           default 5, seeds 1 through N; deterministic backends
                           run once whatever N is)
 --qubit-budget N the largest problem, in vertices, a quantum-circuit
                           backend may attempt (default 16, from
                           qoregraph/parameters.py). qaoa and qaoa-mps consume
                           it, 1 qubit per variable each, and refuse an input
                           above budget with the numbers in the message: qaoa
                           is a depth-p QAOA statevector solve of the QUBO with
                           CVaR-trained angles; qaoa-mps emulates the same
                           circuit as a matrix-product state, so its reach is
                           set by the bond dimension rather than the
                           statevector cap. The reduce stage's job is to bring the
                           kernel at or below budget, and this flag is the
                           contract that checks it; the matrix records an
                           over-budget cell as skipped rather than failing the
                           sweep. The emulation cap (22 vertices,
                           MAX_STATEVECTOR_N) is a separate limit on qaoa only,
                           with its own message; qaoa-mps replaces it by the
                           bond dimension chi_max, an accuracy budget whose
                           truncation the emulation reports
 --output-dir PATH results directory (default: results)
 --jobs N solve N instances at a time in separate processes
                           (run and benchmark only, default 1: serial, identical
                           output to any N, only wall-clock time changes). Parallel
                           in separate processes (each instance is independent, no shared
                           state); helps on a real multi-core
                           machine for a large --instance all sweep; on a
                           single-core machine it only adds process-spawn
                           overhead, measured directly (17.3s at --jobs 1 against
                           18.6s at --jobs 4 on the 1-core machine this was built
                           on) away
 --solution V [V...] proposed solution vertices (check only)
 --p N QAOA depth (precondition takes 1 value, default 2;
                           circuit-cost takes 1 or more, default 1 2)
 --backend N backend qubit count to check the circuit cost against (circuit-cost only)
 --sweeps N annealing sweep budget per route (reformulation-gap only, default 300)
 --decomposition NAME louvain (default), greedy-modularity, or light-cone (patch only)
 --n-complexes N planted complexes to generate (complexes only, default 4)
 --cutoff F confidence threshold in [0, 1] (complexes only, default 0.7)
 --seed N random seed (complexes only, default 1)
 -h, --help show this message and exit
"""

from __future__ import annotations

import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "src"))

from qoregraph.matrix import format_cells, run_matrix
from qoregraph.parameters import DEFAULT_QUBIT_BUDGET, MATRIX_SEED_COUNT
from qoregraph.solvers.qaoa_solver import SolverBudgetError
from qoregraph.solvers.dispatch import (
    SolverUnavailableError,
    solve_independent_set,
    solve_max_cut_side,
)
from qoregraph.preconditioning.benchmark import compare_preconditioned_vs_baseline
from qoregraph.quantum.budget import circuit_budget
from qoregraph.check import check_solution
from qoregraph.tools.complexes import evaluate_recovery, generate_synthetic_ppi_network, reduce_complexes
from qoregraph.graphs import cut_value
from qoregraph.reduction.repair import repair_to_independent_set, repair_to_independent_set_with_budget
from qoregraph.solvers.baselines import greedy_independent_set
from qoregraph.solvers.maxcut import (
    community_warm_start_max_cut,
    correlation_matrix_precondition_max_cut,
    local_search_max_cut,
    maxcut_qubo,
    vector_program_max_cut,
)
from qoregraph.preconditioning.patch import (
    default_patch_angles,
    greedy_modularity_patches,
    improve_by_patches,
    light_cone_patches,
    louvain_patches,
    patch_coverage,
    patch_efficiency,
)
from qoregraph.pipeline import run_instance, solve
from qoregraph.reporting.figures import (
    plot_kernel_size,
    plot_matrix_stage_time,
    plot_matrix_value,
    plot_fraction_removed,
)
from qoregraph.problems.instances import ProblemInstance, load_problem, problem_paths
from qoregraph.reduction.reduce import reduce_independent_set
from qoregraph.reduction.reformulate import reformulate
from qoregraph.reduction.reformulation_gap import compare_reformulations
from qoregraph.reporting.log import write_result_row

ROOT = pathlib.Path(__file__).resolve().parent
PROBLEM_DIR = ROOT / "problems"
DEFAULT_OUTDIR = ROOT / "results"


def _qubit_budget(options: dict) -> int:
    """--qubit-budget resolved once, default from qoregraph.parameters."""
    value = int(options.get("qubit-budget", [str(DEFAULT_QUBIT_BUDGET)])[0])
    if value < 1:
        raise SystemExit(f"--qubit-budget must be at least 1, got {value}")
    return value


KNOWN_FLAGS = (
    "backend", "cutoff", "dcqo-backend", "dcqo-method", "decomposition", "density", "family",
    "instance", "jobs", "mps-bond-dimension", "n", "n-complexes", "no-reduce", "output-dir", "p",
    "pipeline", "problems-dir", "qubit-budget", "seed", "seeds", "simulator", "solution", "solver", "split", "sweeps",
)


def parse_args(args: list[str]) -> dict[str, list[str]]:
    """Collect --flag value [value...] pairs; a bare flag maps to true.

    A flag outside KNOWN_FLAGS, or a value before the first flag, is
    refused by name, so a misspelt flag stops the run instead of leaving
    its setting at the default.
    """
    options: dict[str, list[str]] = {}
    i = 0
    while i < len(args):
        token = args[i]
        if token.startswith("--"):
            name = token[2:]
            if name not in KNOWN_FLAGS:
                raise SystemExit(f"unknown flag --{name}; choose from {', '.join('--' + f for f in KNOWN_FLAGS)}")
            values: list[str] = []
            i += 1
            while i < len(args) and not args[i].startswith("--"):
                values.append(args[i])
                i += 1
            options[name] = values if values else ["true"]
        else:
            raise SystemExit(f"unexpected argument {token!r} before any flag; every value follows its --flag")
    return options


def _dcqo_backend(options: dict) -> str:
    """--dcqo-backend resolved once, default from qoregraph.parameters."""
    from qoregraph.parameters import DCQO_BACKEND
    from qoregraph.problems.classes import DCQO_AVAILABLE

    value = options.get("dcqo-backend", [DCQO_BACKEND])[0]
    if not DCQO_AVAILABLE:
        return value
    from qoregraph.solvers.dcqo_solver import DCQO_BACKENDS

    if value not in DCQO_BACKENDS:
        raise SystemExit(f"--dcqo-backend must be one of {DCQO_BACKENDS}, got {value!r}")
    return value


def _engine(options: dict) -> str:
    """--simulator resolved once: "numpy" (default) or "aer", the execution
    engine for qaoa, qaoa-layerwise, adapt-qaoa, and qaoa-mps; ignored
    by every other solver, the same reach as _dcqo_backend. QAOA_ENGINES,
    ADAPT_ENGINES, and MPS_ENGINES are checked equal by
    tests/test_dispatch.py::test_engine_tuples_agree, so any 1 of them
    names the valid set here."""
    from qoregraph.solvers.qaoa_solver import QAOA_ENGINES

    value = options.get("simulator", ["numpy"])[0]
    if value not in QAOA_ENGINES:
        raise SystemExit(f"--simulator must be one of {QAOA_ENGINES}, got {value!r}")
    return value


def _dcqo_method(options: dict) -> str:
    """--dcqo-method resolved once, default from qoregraph.parameters:
    solver="dcqo"'s counterdiabatic ansatz; ignored by every other
    solver, the same reach as _dcqo_backend."""
    from qoregraph.parameters import DCQO_METHOD
    from qoregraph.problems.classes import DCQO_AVAILABLE

    value = options.get("dcqo-method", [DCQO_METHOD])[0]
    if not DCQO_AVAILABLE:
        return value
    from qoregraph.quantum.dcqo import CDMethod

    valid = tuple(member.value for member in CDMethod)
    if value not in valid:
        raise SystemExit(f"--dcqo-method must be one of {valid}, got {value!r}")
    return value


def _mps_bond_dimension(options: dict) -> int | None:
    """--mps-bond-dimension resolved once, default from
    qoregraph.parameters: --solver dcqo's backend="mps" simulation
    fidelity cap; ignored by every other solver and by solver="dcqo"
    itself when --dcqo-backend is not "mps". "none" (case-insensitive)
    requests Aer's own uncapped behaviour, the default through version
    0.4.1, kept reachable by name for a caller with reason to want it
    even though it is no longer the default (uncapped was never
    the fastest or the most accurate result on any of 5 swept
    instances, and hung past 75 seconds on 3 of the 5). Any other value
    must parse as a positive integer."""
    from qoregraph.parameters import DCQO_MPS_BOND_DIMENSION

    raw = options.get("mps-bond-dimension", [str(DCQO_MPS_BOND_DIMENSION)])[0]
    if raw.lower() == "none":
        return None
    try:
        value = int(raw)
    except ValueError:
        raise SystemExit(f"--mps-bond-dimension must be a positive integer or \"none\", got {raw!r}") from None
    if value < 1:
        raise SystemExit(f"--mps-bond-dimension must be a positive integer or \"none\", got {raw!r}")
    return value


def _hybrid_mode(options: dict) -> str:
    """--split resolved once: "rules" (default, the existing
    six reduction rules run_instance already applies) or "communities"
    (Louvain partition, qoregraph.preconditioning.subgraphs.
    divide_by_community, a different route bypassing
    run_instance entirely; see _run_and_log's own branch)."""
    value = options.get("split", ["rules"])[0]
    if value not in ("rules", "communities"):
        raise SystemExit(f"--split must be 'rules' or 'communities', got {value!r}")
    value = {"rules": "deterministic", "communities": "community"}[value]
    return value


def _load_instances(options: dict) -> list[ProblemInstance]:
    """--instance NAME [NAME...] (an on-disk, committed instance, "all"
    expanding to every file, problem_paths's own existing behaviour)
    or --family NAME --n N [--density D] [--seed S], a parametric
    instance generated on demand rather than read from disk. --n all
    expands over qoregraph.problems.families's own default_sweep_params,
    the identical grid sweep_support.py already names for exactly this
    purpose, so "all" has 1 meaning here too, not a guess at generation
    time; every generated instance's own weight_seed is set equal to
    its own seed, so 2 different seeds also draw independent weights,
    not only a different topology.

    Restores the parametric-instance ergonomics unified_solve.py had
    and run.py's own rewrite did not carry forward (an ergonomics gap,
    not a lost capability: sweep_support.load_graph already provided
    the underlying generation for anything importing it directly). Not
    a bit-for-bit match to that other route, stated here rather than
    left for a reader to discover by comparing numbers: this command
    weights each vertex through ProblemInstance's own
    assign_synthetic_weights (integer weights, random.Random), the
    same mechanism every other generator-based instance in this file
    already uses, not sweep_support.load_graph's own
    erdos_renyi_mwis_graph (float weights, numpy's own generator); the
    same seed through the 2 routes produces the same graph topology
    but different weights, checked directly rather than assumed to
    coincide (n=12, density=0.4, seed=5: 32.0 here, 28.5518 there).

    Raises
    ------
    SystemExit
        If neither --instance nor --family is given; if --family names
        a family that is not registered, or is registered but not
        parametric (only "erdos-renyi" is, currently); if --family is
        given without --n; or if --n, --density, or --seed do not
        parse as the expected type.
    """
    family = options.get("family")
    if family:
        return _load_parametric_instances(family[0], options)
    names = options.get("instance")
    if not names:
        raise SystemExit("--instance NAME [NAME ...] is required, or --family NAME with --n N")
    directory = options.get("problems-dir", [str(PROBLEM_DIR)])[0]
    return [load_problem(path) for path in problem_paths(names, directory)]


def _load_parametric_instances(family_name: str, options: dict) -> list[ProblemInstance]:
    from qoregraph.problems.families import family_spec

    try:
        spec = family_spec(family_name)
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    if spec.kind != "parametric":
        raise SystemExit(
            f"--family {family_name!r} is a committed family (instances on disk under "
            f"problems/{family_name}/); use --instance NAME, not --family, for it"
        )
    if family_name != "erdos-renyi":
        raise SystemExit(  # pragma: no cover (no 2nd parametric family registered yet)
            f"--family {family_name!r} is parametric but this command only knows how to build "
            f"a ProblemInstance for 'erdos-renyi' so far"
        )

    n_values = options.get("n")
    if not n_values:
        raise SystemExit(f"--family {family_name!r} is parametric; --n N is required (or --n all)")

    if n_values[0] == "all":
        grid = spec.default_sweep_params
        combos = [(n, d, s) for n in grid["n"] for d in grid["density"] for s in grid["seed"]]
    else:
        n = int(n_values[0])
        density = float(options.get("density", ["0.3"])[0])
        seed = int(options.get("seed", ["1"])[0])
        combos = [(n, density, seed)]

    instances = []
    for n, density, seed in combos:
        name = f"{family_name}_n{n}_p{density}_seed{seed}"
        instances.append(
            ProblemInstance(
                name=name,
                problem=spec.problem_type,
                generator="erdos_renyi",
                file=None,
                n=n,
                p=density,
                d=None,
                seed=seed,
                weight_seed=seed,
                weights=None,
                reformulation="penalty",
                solver="highs",
                output=name,
            )
        )
    return instances


def _coerce_vertex(token: str):
    try:
        return int(token)
    except ValueError:
        return token


def cmd_reduce(options: dict) -> None:
    from qoregraph.problems.classes import problem_class

    for instance in _load_instances(options):
        cls = problem_class(instance.problem)
        if not cls.can_reduce:
            # The reason is the registry's own statement, so this line
            # and the registry cannot disagree.
            print(f"{instance.name}: {cls.why_no_reduction}")
            continue
        graph = instance.build_graph()
        from qoregraph.graphs import complement

        working = complement(graph) if instance.problem in ("maxcl", "mwcl") else graph
        result = reduce_independent_set(working)
        solved = ", solved by reduction alone" if result.n_after_reduction == 0 else ""
        print(
            f"{instance.name}: {result.n_before_reduction} sites, {result.n_after_reduction} left after reduction "
            f"({100 * result.fraction_removed:.1f}% removed{solved})"
        )


def cmd_baseline(options: dict) -> None:
    """The chosen backend run directly on the built graph, no reduce
    stage: the comparison point "run" is measured against. Every
    backend goes through qoregraph.solvers.dispatch, the same entry the
    pipeline's kernel solve uses, so this path and that one cannot
    drift apart per backend."""
    solver_override = options.get("solver", [None])[0]
    dcqo_backend = _dcqo_backend(options)
    engine = _engine(options)
    dcqo_method = _dcqo_method(options)
    mps_bond_dimension = _mps_bond_dimension(options)
    for instance in _load_instances(options):
        solver = solver_override or instance.solver
        graph = instance.build_graph()
        try:
            if instance.problem == "maxcut":
                side = solve_max_cut_side(
                    graph,
                    solver,
                    instance.seed,
                    qubit_budget=_qubit_budget(options),
                    dcqo_backend=dcqo_backend,
                    engine=engine,
                    dcqo_method=dcqo_method,
                    mps_bond_dimension=mps_bond_dimension,
                )
                print(f"{instance.name}: maxcut solve-direct ({solver}) value={round(cut_value(graph, side), 6)}")
                continue

            if instance.problem == "maxcover":
                from qoregraph.graphs import coverage_value
                from qoregraph.solvers.dispatch import solve_coverage

                raw = solve_coverage(
                    graph, instance.budget, solver, instance.seed,
                    qubit_budget=_qubit_budget(options), dcqo_backend=dcqo_backend,
                    engine=engine, dcqo_method=dcqo_method, mps_bond_dimension=mps_bond_dimension,
                )
                from qoregraph.reduction.repair import repair_to_budget

                solution = repair_to_budget(graph, raw, instance.budget)
                value = coverage_value(graph, solution)
                print(
                    f"{instance.name}: maxcover solve-direct ({solver}, budget={instance.budget}, "
                    f"no reduction) value={round(value, 6)}"
                )
                continue

            from qoregraph.graphs import complement, total_node_weight

            working = complement(graph) if instance.problem in ("maxcl", "mwcl") else graph
            raw = solve_independent_set(
                working,
                solver,
                instance.seed,
                qubit_budget=_qubit_budget(options),
                dcqo_backend=dcqo_backend,
                engine=engine,
                dcqo_method=dcqo_method,
                mps_bond_dimension=mps_bond_dimension,
                budget=instance.budget,
            )
        except (SolverUnavailableError, SolverBudgetError) as exc:
            raise SystemExit(f"--solver {solver}: {exc}") from exc
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        chosen = (
            repair_to_independent_set_with_budget(working, raw, instance.budget)
            if instance.budget is not None
            else repair_to_independent_set(working, raw)
        )
        if instance.problem == "minvc":
            solution = frozenset(graph.nodes) - chosen
        else:
            solution = chosen
        value = total_node_weight(graph, solution)
        budget_note = f", budget={instance.budget}" if instance.budget is not None else ""
        print(f"{instance.name}: {instance.problem} solve-direct ({solver}{budget_note}, no reduction) value={round(value, 6)}")


def _run_and_log(options: dict) -> list[tuple[str, "ProblemInstance", "object"]]:
    """Solve every named instance once, write its run-log row, print the 1-line
    summary, and return (label, instance, result) triples so a caller (cmd_run,
    cmd_benchmark) can build a figure from the same results without re-solving.

    --split communities takes a different path, documented
    where it branches below, rather than passing through run_instance
    at all: it is not yet integrated into RunResult, run_log.tsv, or
    the reduction-fraction/kernel-size figures, which all assume the
    reduce-or-not shape run_instance produces. Stated here rather than
    discovered as a missing row: --split communities prints its own
    summary line per instance and is not written to run_log.tsv or
    plotted.

    --jobs N solves N instances at a time in separate processes
    (concurrent.futures.ProcessPoolExecutor), parallelism rather
    than threads sharing 1 GIL, since run_instance is CPU-bound and each
    instance is fully independent (no shared mutable state, nothing 1
    instance's solve reads or writes that another's does). Results are
    still written and printed in the original instance order, not
    completion order, so run_log.tsv and the printed summary carry the
    same answers in the same rows as a --jobs 1 run, whatever N is;
    only the 3 wall-clock timing columns and the total time change,
    since 2 runs never share a clock. Default --jobs 1 (serial) leaves every
    existing behaviour, including error messages and output ordering,
    completely unchanged unless a caller explicitly asks for more.
    """
    outdir = options.get("output-dir", [str(DEFAULT_OUTDIR)])[0]
    jobs = int(options.get("jobs", ["1"])[0])
    if jobs < 1:
        raise SystemExit(f"--jobs must be at least 1, got {jobs}")
    instances = _load_instances(options)
    solver_override = options.get("solver", [None])[0]
    qubit_budget = _qubit_budget(options)
    dcqo_backend = _dcqo_backend(options)
    engine = _engine(options)
    dcqo_method = _dcqo_method(options)
    mps_bond_dimension = _mps_bond_dimension(options)
    hybrid_mode = _hybrid_mode(options)

    if hybrid_mode == "community":
        from qoregraph.graphs import complement, is_independent_set, total_node_weight
        from qoregraph.preconditioning.subgraphs import divide_by_community

        rows = []
        for instance in instances:
            if instance.problem == "maxcut":
                raise SystemExit("--split communities is not implemented for maxcut")
            if instance.problem == "maxcover":
                raise SystemExit("--split communities is not implemented for maxcover")
            from qoregraph.problems.classes import problem_class

            cls = problem_class(instance.problem)
            solver = solver_override or instance.solver
            graph = instance.build_graph()
            working = complement(graph) if instance.problem in ("maxcl", "mwcl") else graph
            t0 = time.perf_counter()
            try:
                raw = divide_by_community(
                    working,
                    solver,
                    seed=instance.seed,
                    qubit_budget=qubit_budget,
                    dcqo_backend=dcqo_backend,
                    engine=engine,
                    dcqo_method=dcqo_method,
                    mps_bond_dimension=mps_bond_dimension,
                )
            except (SolverUnavailableError, SolverBudgetError) as exc:
                raise SystemExit(f"--solver {solver}: {exc}") from exc
            elapsed = time.perf_counter() - t0
            solution = frozenset(graph.nodes) - raw if cls.answer_from_independent_set == "other_vertices" else raw
            value = total_node_weight(graph, solution)
            feasible = is_independent_set(working, raw)
            print(
                f"{instance.name}: {instance.problem} split=communities ({solver}) "
                f"value={value} feasible={feasible} time={elapsed:.3f}s"
            )
            rows.append((instance.name, instance, None))
        return rows

    reduce_stage = "no-reduce" not in options
    plan_override = options.get("pipeline", [None])[0]
    if plan_override is not None:
        from qoregraph.plans import plan as _validate_plan

        try:
            _validate_plan(plan_override)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc

    from functools import partial

    solve_one = partial(
        run_instance,
        solver=solver_override,
        reduce=reduce_stage,
        qubit_budget=qubit_budget,
        pipeline=plan_override,
        dcqo_backend=dcqo_backend,
        engine=engine,
        dcqo_method=dcqo_method,
        mps_bond_dimension=mps_bond_dimension,
    )

    try:
        if jobs == 1:
            results = [solve_one(instance) for instance in instances]
        else:
            from concurrent.futures import ProcessPoolExecutor

            with ProcessPoolExecutor(max_workers=jobs) as pool:
                results = list(pool.map(solve_one, instances))
    except (SolverUnavailableError, SolverBudgetError) as exc:
        raise SystemExit(f"--solver {solver_override}: {exc}") from exc
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    rows = []
    for instance, result in zip(instances, results):
        path = write_result_row(result, instance, outdir)
        print(
            f"{instance.name}: {result.problem} value={result.value} "
            f"({result.goal}) fraction_removed={result.fraction_removed:.4f} "
            f"-> {path}"
        )
        rows.append((instance.name, instance, result))
    return rows


def cmd_run(options: dict) -> None:
    _run_and_log(options)


def cmd_benchmark(options: dict) -> None:
    rows = _run_and_log(options)
    outdir = pathlib.Path(options.get("output-dir", [str(DEFAULT_OUTDIR)])[0])
    log_path = outdir / "run_log.tsv"
    if log_path.exists():
        print("\n" + log_path.read_text())

    labelled = [(name, result) for name, _, result in rows if result is not None]
    if labelled:
        figures_dir = outdir / "figures"
        reduction_path = plot_fraction_removed(labelled, figures_dir / "fraction_removed.png")
        kernel_path = plot_kernel_size(labelled, figures_dir / "kernel_size.png")
        print(f"\nfigures: {reduction_path}, {kernel_path}")
    elif rows:
        print("\n(--split communities results are not yet plotted; see _run_and_log's own docstring)")


def cmd_matrix(options: dict) -> None:
    """The ablation matrix; the grid itself lives in qoregraph.matrix,
    and this command only resolves instances, the solver set, and the
    seed sweep, then prints the aggregated table and writes the
    per-instance figures.

    Instances are grouped by problem engine (independent_set, maxcut,
    coverage; qoregraph.problems.classes.problem_class(...).solved_as)
    because the default solver sets differ per engine (there is no
    independent-set analogue of vector-program, no Max-Cut route
    through greedy or the MILP, and no greedy or pi-gnn baseline for
    coverage), and an explicitly named solver invalid for an instance's
    engine is a hard error naming the allowed set. A 2-way maxcut-versus-
    everything split was used here before the package, which put
    coverage instances in the "everything else" bucket alongside
    independent-set ones; a mixed independent-set-and-coverage --instance
    set then crashed or silently applied the wrong solver set, since the
    2 engines' own default_solvers differ. Grouping by the actual
    engine, once, fixes every problem pair this way, not only that one.
    """
    outdir = pathlib.Path(options.get("output-dir", [str(DEFAULT_OUTDIR)])[0])
    qubit_budget = _qubit_budget(options)
    seed_count = int(options.get("seeds", [str(MATRIX_SEED_COUNT)])[0])
    if seed_count < 1:
        raise SystemExit(f"--seeds must be at least 1, got {seed_count}")
    seeds = list(range(1, seed_count + 1))
    named_solvers = options.get("solver")
    instances = _load_instances(options)

    from qoregraph.problems.classes import problem_class

    groups: dict[str, list] = {}
    for instance in instances:
        groups.setdefault(problem_class(instance.problem).solved_as, []).append(instance)

    all_cells = []
    all_rows: dict = {}
    all_skipped: list[str] = []
    log_path = None

    try:
        for group_instances in groups.values():
            solvers = named_solvers or list(problem_class(group_instances[0].problem).default_solvers)
            log_path, cells, rows, skipped = run_matrix(group_instances, solvers, seeds, outdir, qubit_budget)
            all_cells.extend(cells)
            all_rows.update(rows)
            all_skipped.extend(skipped)
    except SolverUnavailableError as exc:
        raise SystemExit(str(exc)) from exc
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    print(format_cells(all_cells, all_skipped))
    print(f"\nlog: {log_path}")

    figures_dir = outdir / "figures"
    figure_paths = []
    for instance in instances:
        if not any(cell.instance == instance.name for cell in all_cells):
            continue  # every cell skipped (over budget); nothing to draw
        value_path = plot_matrix_value(all_cells, instance.name, figures_dir / f"matrix_value_{instance.name}.png")
        time_path = plot_matrix_stage_time(
            all_rows[instance.name], instance.name, figures_dir / f"matrix_time_{instance.name}.png"
        )
        figure_paths.extend([str(value_path), str(time_path)])
    print("figures: " + ", ".join(figure_paths))


def cmd_check(options: dict) -> None:
    instances = _load_instances(options)
    if len(instances) != 1:
        raise SystemExit("check takes exactly 1 --instance")
    instance = instances[0]
    solution_tokens = options.get("solution")
    if solution_tokens is None:
        raise SystemExit("--solution V [V ...] is required")
    solution = frozenset(_coerce_vertex(t) for t in solution_tokens)
    graph = instance.build_graph()
    try:
        result = check_solution(graph, instance.problem, solution, budget=instance.budget)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    print(f"{instance.name}: {result.message} (feasible={result.feasible}, maximal={result.maximal})")


def _kernel_for(instance: ProblemInstance):
    """Build instance's graph and reduce it (through the complement for
    MAXCL/MWCL), returning (graph, working_graph, reduction). Shared by
    cmd_precondition and cmd_patch, both of which act on the kernel, per
    Recommendation 2's "on the kernel only"."""
    from qoregraph.graphs import complement

    graph = instance.build_graph()
    working = complement(graph) if instance.problem in ("maxcl", "mwcl") else graph
    reduction = reduce_independent_set(working)
    return graph, working, reduction


def cmd_precondition(options: dict) -> None:
    from qoregraph.quantum.qaoa import MAX_STATEVECTOR_N

    p = int(options.get("p", ["2"])[0])
    for instance in _load_instances(options):
        if instance.problem == "maxcut":
            print(f"{instance.name}: preconditioning is not implemented for maxcut in the package")
            continue
        if instance.problem == "maxcover":
            print(f"{instance.name}: preconditioning is not implemented for maxcover in the package")
            continue
        _, _, reduction = _kernel_for(instance)
        if reduction.n_after_reduction == 0:
            print(f"{instance.name}: kernel is empty (bypass), nothing to precondition")
            continue
        if reduction.n_after_reduction > MAX_STATEVECTOR_N:
            print(
                f"{instance.name}: n_after_reduction={reduction.n_after_reduction} exceeds MAX_STATEVECTOR_N="
                f"{MAX_STATEVECTOR_N}; angle training needs an exact statevector over the "
                f"whole kernel (train.py has no light-cone route for CVaR itself, unlike the "
                f"single-qubit and pairwise correlators precondition.py otherwise uses), so "
                f"this instance is out of reach for this command as built. See docs/usage.md."
            )
            continue

        def qubo_builder(g, route=instance.reformulation):
            return reformulate(g, route)

        result = compare_preconditioned_vs_baseline(reduction.kernel, qubo_builder, instance.name, p=p)
        print(
            f"{instance.name}: n_after_reduction={reduction.n_after_reduction} "
            f"preconditioned value={result.preconditioned_value} time={result.preconditioned_seconds:.4f}s "
            f"(train={result.training_seconds:.4f}s corr={result.correlator_seconds:.4f}s) | "
            f"un-preconditioned value={result.unpreconditioned_value} time={result.unpreconditioned_seconds:.4f}s | "
            f"preconditioning_wins={result.preconditioning_wins}"
        )


def cmd_patch(options: dict) -> None:
    decomposition = options.get("decomposition", ["louvain"])[0]
    for instance in _load_instances(options):
        if instance.problem == "maxcut":
            print(f"{instance.name}: patch improvement is not implemented for maxcut in the package")
            continue
        if instance.problem == "maxcover":
            print(f"{instance.name}: patch improvement is not implemented for maxcover in the package")
            continue
        _, _, reduction = _kernel_for(instance)
        if reduction.n_after_reduction == 0:
            print(f"{instance.name}: kernel is empty (bypass), nothing to patch-improve")
            continue
        kernel = reduction.kernel

        def qubo_builder(g, route=instance.reformulation):
            return reformulate(g, route)

        full_qubo = qubo_builder(kernel)
        start = greedy_independent_set(kernel)
        start_value = full_qubo.evaluate(start)

        if decomposition == "louvain":
            patches = louvain_patches(kernel, seed=instance.seed)
        elif decomposition == "greedy-modularity":
            patches = greedy_modularity_patches(kernel)
        elif decomposition == "light-cone":
            patches = light_cone_patches(kernel, radius=1)
        else:
            raise SystemExit(
                f"--decomposition must be louvain, greedy-modularity, or light-cone, got {decomposition!r}"
            )

        updated = improve_by_patches(kernel, qubo_builder, start, patches, seed=instance.seed)
        updated_value = full_qubo.evaluate(updated)
        print(
            f"{instance.name}: n_after_reduction={reduction.n_after_reduction} patches={len(patches)} ({decomposition}) "
            f"start_value={start_value} after_patch_value={updated_value}"
        )


def cmd_reformulation_gap(options: dict) -> None:
    sweeps = int(options.get("sweeps", ["300"])[0])
    for instance in _load_instances(options):
        if instance.problem == "maxcut":
            print(f"{instance.name}: reformulation-gap is not implemented for maxcut in the package")
            continue
        if instance.problem == "maxcover":
            print(f"{instance.name}: reformulation-gap is not implemented for maxcover in the package")
            continue
        _, _, reduction = _kernel_for(instance)
        if reduction.n_after_reduction == 0:
            print(f"{instance.name}: kernel is empty (bypass), nothing to compare")
            continue
        result = compare_reformulations(reduction.kernel, instance.name, sweeps=sweeps, seed=instance.seed)
        print(
            f"{instance.name}: n_after_reduction={result.n_after_reduction} optimum={result.optimum_weight} | "
            f"penalty ratio={result.penalty.approximation_ratio:.4f} "
            f"raw_feasible={result.penalty.raw_feasible} | "
            f"profit ratio={result.profit.approximation_ratio:.4f} "
            f"raw_feasible={result.profit.raw_feasible} | "
            f"gap(profit-penalty)={result.gap:+.4f}"
        )


def cmd_stats(options: dict) -> None:
    depths = [int(v) for v in options.get("p", ["1", "2"])]
    backend = options.get("backend", [None])[0]
    backend_qubits = int(backend) if backend is not None else None

    for instance in _load_instances(options):
        graph = instance.build_graph()
        if instance.problem == "maxcut":
            targets = [("full instance", graph)]
        elif instance.problem == "maxcover":
            # coverage_qubo, not graph, is passed to circuit_budget: the
            # coverage penalty couples every vertex pair, not only graph
            # edges (qoregraph.coverage.coverage_qubo's own docstring
            # states why), so circuit_budget(graph, ...) undercounts the
            # true two-qubit gate count by the same margin a sparse
            # graph undercounts a complete one. No kernel row: coverage
            # has no reduce stage (problems/classes.py's own
            # why_no_reduction), so "full instance" is the only target.
            from qoregraph.coverage import coverage_qubo

            targets = [("full instance", coverage_qubo(graph, instance.budget))]
        else:
            _, working, reduction = _kernel_for(instance)
            targets = [("full instance", working), ("kernel", reduction.kernel)]

        for label, target_graph in targets:
            for p in depths:
                budget = circuit_budget(target_graph, p=p)
                fit_note = ""
                if backend_qubits is not None:
                    fit_note = (
                        f" fits_backend({backend_qubits})={budget.fits(backend_qubits)}"
                    )
                print(
                    f"{instance.name} [{label}] p={p}: qubits={budget.qubits} "
                    f"edges={budget.edges} one_qubit_gates={budget.one_qubit_gates} "
                    f"two_qubit_gates={budget.two_qubit_gates} "
                    f"two_qubit_depth={budget.two_qubit_depth}{fit_note}"
                )


def cmd_maxcut_precondition(options: dict) -> None:
    seed_override = options.get("seed", [None])[0]
    p = int(options.get("p", ["1"])[0])
    sweeps = int(options.get("sweeps", ["300"])[0])

    for instance in _load_instances(options):
        if instance.problem != "maxcut":
            print(f"{instance.name}: maxcut-precondition only applies to maxcut instances")
            continue
        graph = instance.build_graph()
        seed = int(seed_override) if seed_override is not None else instance.seed

        local_search_side = local_search_max_cut(graph, seed=seed)
        local_search_value = cut_value(graph, local_search_side)

        vector_program_side = vector_program_max_cut(graph, seed=seed)
        vector_program_value = cut_value(graph, vector_program_side)

        warm_side = community_warm_start_max_cut(graph, seed=seed)
        warm_value = cut_value(graph, warm_side)

        angles = default_patch_angles(p=p, seed=1, qubo_builder=maxcut_qubo).angles
        precond_side, correlations = correlation_matrix_precondition_max_cut(
            graph, angles=angles, sweeps=sweeps, seed=seed
        )
        precond_value = cut_value(graph, precond_side)

        print(
            f"{instance.name}: n={graph.number_of_nodes()} edges={graph.number_of_edges()} | "
            f"local_search={local_search_value} | vector_program={vector_program_value} | "
            f"community_warm_start={warm_value} | correlation_precondition(p={p})={precond_value}"
        )

        # The decomposition comparison (Louvain versus greedy-modularity versus
        # light-cone), all 3 wired through the same generic improve_by_patches
        # this package's independent-set family already uses, applied here to
        # maxcut_qubo directly, both made possible by the same boundary_
        # conditioned_qubo generalisation that fixed patch.py's Max-Cut
        # incompatibility (see docs/notes.md).
        full_qubo = maxcut_qubo(graph)
        start = local_search_side
        start_value = full_qubo.evaluate(start)
        for family_name, patches in (
            ("louvain", louvain_patches(graph, seed=seed)),
            ("greedy-modularity", greedy_modularity_patches(graph)),
            ("light-cone", light_cone_patches(graph, radius=1)),
        ):
            updated = improve_by_patches(graph, maxcut_qubo, start, patches, angles=angles, seed=seed)
            updated_value = full_qubo.evaluate(updated)
            coverage = patch_coverage(graph, patches)
            efficiency = patch_efficiency(graph, patches)
            print(
                f"  patch[{family_name}]: patches={len(patches)} coverage={coverage:.3f} "
                f"efficiency={efficiency:.3f} start={start_value} after={updated_value}"
            )


def cmd_quantum_walk(options: dict) -> None:
    """Compare the standard (hypercube-CTQW) QAOA mixer against the
    Grover (complete-graph-CTQW) mixer on the same kernel, same angles,
    reporting each circuit's own expectation value and best-sampled
    value, computed exactly (no sampling noise, no hardware queue)."""
    from qoregraph.quantum.qaoa import (
        MAX_STATEVECTOR_N,
        gate_statevector,
        grover_mixer_gate_statevector,
    )
    from qoregraph.quantum.ising import qubo_to_ising
    from qoregraph.quantum.train import _all_bitstring_values

    p = int(options.get("p", ["1"])[0])

    for instance in _load_instances(options):
        if instance.problem == "maxcover":
            print(f"{instance.name}: quantum-walk is not implemented for maxcover in the package")
            continue
        graph = instance.build_graph()
        if instance.problem == "maxcut":
            target_graph, qubo = graph, maxcut_qubo(graph)
        else:
            _, _, reduction = _kernel_for(instance)
            if reduction.n_after_reduction == 0:
                print(f"{instance.name}: kernel is empty (bypass), nothing to compare")
                continue
            target_graph, qubo = reduction.kernel, reformulate(reduction.kernel, instance.reformulation)

        if target_graph.number_of_nodes() > MAX_STATEVECTOR_N:
            print(
                f"{instance.name}: n={target_graph.number_of_nodes()} exceeds "
                f"MAX_STATEVECTOR_N={MAX_STATEVECTOR_N}; both mixers need an exact statevector"
            )
            continue

        model = qubo_to_ising(qubo)
        angles = default_patch_angles(p=p, seed=1, qubo_builder=maxcut_qubo if instance.problem == "maxcut" else None).angles
        values = _all_bitstring_values(model, qubo)

        standard_state = gate_statevector(model, angles)
        walk_state = grover_mixer_gate_statevector(model, angles)
        standard_probs = abs(standard_state) ** 2
        walk_probs = abs(walk_state) ** 2

        standard_expectation = float((standard_probs * values).sum())
        walk_expectation = float((walk_probs * values).sum())
        standard_mode = float(values[standard_probs.argmax()])
        walk_mode = float(values[walk_probs.argmax()])

        print(
            f"{instance.name}: n={model.n} p={p} | standard mixer: expectation={standard_expectation:.3f} "
            f"mode={standard_mode:.3f} | quantum-walk (Grover) mixer: expectation={walk_expectation:.3f} "
            f"mode={walk_mode:.3f}"
        )


def cmd_complexes(options: dict) -> None:
    n_complexes = int(options.get("n-complexes", ["4"])[0])
    cutoff = float(options.get("cutoff", ["0.7"])[0])
    seed = int(options.get("seed", ["1"])[0])

    instance = generate_synthetic_ppi_network(n_complexes=n_complexes, seed=seed)
    result = reduce_complexes(instance.graph, cutoff=cutoff)
    recovery = evaluate_recovery(result.solution, instance.complexes)

    planted_sizes = sorted((len(c) for c in instance.complexes), reverse=True)
    print(
        f"synthetic PPI network: {instance.graph.number_of_nodes()} proteins, "
        f"{n_complexes} planted complexes (sizes {planted_sizes}), cutoff={cutoff}"
    )
    print(
        f"detected: {len(result.solution)} proteins, value={result.value} "
        f"-> best match Jaccard={recovery['jaccard']:.3f} against a planted complex of size "
        f"{len(recovery['best_match']) if recovery['best_match'] else 0}"
    )
    print("this is synthetic data; see docs/notes.md for why real STRING/CORUM/CYC2008 data is not used here")


COMMANDS = {
    "reduce": cmd_reduce,
    "solve-direct": cmd_baseline,
    "run": cmd_run,
    "benchmark": cmd_benchmark,
    "compare": cmd_matrix,
    "check": cmd_check,
    "precondition": cmd_precondition,
    "patch": cmd_patch,
    "circuit-cost": cmd_stats,
    "reformulation-gap": cmd_reformulation_gap,
    "maxcut-precondition": cmd_maxcut_precondition,
    "quantum-walk": cmd_quantum_walk,
    "complexes": cmd_complexes,
}


def main() -> None:
    args = sys.argv[1:]
    if not args or args[0] in ("-h", "--help"):
        print(__doc__)
        return
    command, rest = args[0], args[1:]
    if command not in COMMANDS:
        raise SystemExit(f"unknown command {command!r}; choose from {sorted(COMMANDS)}")
    options = parse_args(rest)
    from qoregraph.problems.instances import InstanceNotFoundError

    try:
        COMMANDS[command](options)
    except InstanceNotFoundError as exc:
        raise SystemExit(f"{exc}; list the committed instances with: ls problems/") from exc


if __name__ == "__main__":
    main()
