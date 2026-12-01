"""The multi-mode (classical / quantum / hybrid) solving engine
scripts/run_sweep.py and scripts/verification_matrix.py both call.

This is not a second CLI. unified_solve.py was one, built for this
project's own studies, and it is retired: run.py is the 1 entry point
a person runs. What survives here is the logic under it, because
run_sweep.py's 6 named campaigns and verification_matrix.py's smoke
tests both call it directly as a library, not through an argument
parser, and that dependency does not go away just because the CLI
wrapped around it does.

Ported, not copied verbatim, in 1 respect that matters: dcqo-mps
disappears as a backend NAME here the same way it disappears
everywhere else in the package. solvers/dcqo_solver.py's
single "dcqo" backend takes backend="statevector" or backend="mps" as
a parameter; every function below that used to special-case
"dcqo-mps" (solve_quantum_direct, solve_hybrid,
_decompose_with_custom_solver's graph-in branch) now just passes
hyperparams.get("dcqo_backend", "statevector") through the ordinary
QUBO-in path, which is a simplification, not a workaround: the
graph-in special case existed only because the old dcqo-mps wrapper
took a raw graph rather than a qoregraph QUBO, and that wrapper no
longer exists.

"community" is wired for the first time here rather than carried over:
scripts/run_sweep.py's own campaign_selector_head_to_head previously
printed "louvain-community is not wired into unified_solve.py's
decompose path" and left it out; qoregraph.preconditioning.subgraphs.
divide_by_community (run.py's own
--split communities) fills that named gap, so ALL_SELECTORS below
includes it for real rather than continuing to document it as absent.
"""

from __future__ import annotations

import pathlib
import sys

import networkx as nx

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from qoregraph.graphs import is_independent_set
from qoregraph.preconditioning.subgraphs import divide_and_conquer, divide_by_community
from qoregraph.problems.families import family_spec
from qoregraph.reduction.reduce import reconstruct_independent_set, reduce_independent_set
from qoregraph.reduction.reformulate import reformulate
from qoregraph.reduction.repair import repair_to_independent_set
from qoregraph.solvers.baselines import (
    greedy_independent_set,
    greedy_weight_independent_set,
    highs_max_independent_set,
)
from qoregraph.solvers.dispatch import solve_independent_set
from qoregraph.solvers.dwave_tabu import dwave_tabu_solve
from qoregraph.solvers.openjij_solver import openjij_anneal
from qoregraph.solvers.warm_start_qaoa_solver import warm_qaoa_solve_qubo
from tools.metrics import approximation_ratio

CLASSICAL_BACKENDS = {"highs", "greedy", "greedy-weight", "dwave-tabu", "openjij-sa"}
QUANTUM_BACKENDS = {"qaoa", "qaoa-warm", "dcqo", "adapt-qaoa"}
DIRECT_QUANTUM_BUDGET = 16
ALL_MODES = ("classical", "quantum", "hybrid")
ALL_PREPROCESSING = ("reduce", "decompose")
ALL_SELECTORS = ("weight-dense", "weight-biased", "edge-sparse", "community")
ALL_BACKENDS = tuple(sorted(CLASSICAL_BACKENDS | QUANTUM_BACKENDS))

RECORD_FIELDS = [
    "family", "instance", "n", "m", "mode", "backend", "preprocessing", "k", "seed",
    "density", "certified_optimum", "status", "raw_feasible", "value", "ratio", "wallclock_s",
]


def load_graph(family: str, instance: str | None, n: int | None, density: float | None, seed: int) -> tuple[nx.Graph, str]:
    """Every problem family, 1 loader, reading qoregraph.problems.families
    so a family added to that registry is available here with no edit."""
    spec = family_spec(family)
    if spec.kind == "committed":
        if instance is None:
            raise ValueError(f"family {family!r} is committed; pass instance=NAME")
        graph = spec.load(instance)
        return graph, instance
    if n is None:
        raise ValueError(f"family {family!r} is parametric; pass n=")
    graph = spec.load(n=n, density=density if density is not None else 0.3, seed=seed)
    return graph, f"{family}_n{n}_p{density}_seed{seed}"


def _qubo_for(graph: nx.Graph, hyperparams: dict):
    multiplier = hyperparams.get("penalty_multiplier")
    if multiplier is not None:
        from tools.penalty import penalty_qubo_with_multiplier

        return penalty_qubo_with_multiplier(graph, multiplier=multiplier)
    return reformulate(graph, "penalty")


def solve_classical_full(graph: nx.Graph, backend: str, seed: int, hyperparams: dict) -> frozenset:
    if backend == "highs":
        return highs_max_independent_set(graph)
    if backend == "greedy":
        return greedy_independent_set(graph)
    if backend == "greedy-weight":
        return greedy_weight_independent_set(graph)
    qubo = _qubo_for(graph, hyperparams)
    if backend == "dwave-tabu":
        return dwave_tabu_solve(qubo, seed=seed).chosen
    if backend == "openjij-sa":
        return openjij_anneal(qubo, method="SA", seed=seed).chosen
    raise ValueError(f"unknown classical backend {backend!r}")


def solve_quantum_direct(graph: nx.Graph, backend: str, seed: int, qubit_budget: int, hyperparams: dict) -> frozenset:
    n = graph.number_of_nodes()
    if n > qubit_budget:
        raise ValueError(
            f"mode=quantum requires the whole instance to fit 1 circuit; "
            f"n={n} exceeds qubit_budget={qubit_budget}. Use mode=hybrid instead."
        )
    qubo = _qubo_for(graph, hyperparams)
    if backend == "qaoa-warm":
        return warm_qaoa_solve_qubo(
            qubo, seed=seed,
            p=hyperparams.get("p", 1),
            max_evaluations=hyperparams.get("max_evaluations", 200),
            top_k=hyperparams.get("top_k", 64),
        )
    if backend == "dcqo":
        from qoregraph.solvers.dispatch import _require_dcqo

        _require_dcqo()

        from qoregraph.solvers.dcqo_solver import dcqo_solve_qubo

        return dcqo_solve_qubo(
            qubo,
            total_time=hyperparams.get("dcqo_total_time", 2.0),
            time_step=hyperparams.get("dcqo_time_step", 0.2),
            backend=hyperparams.get("dcqo_backend", "statevector"),
            mps_bond_dimension=hyperparams.get("mps_chi"),
            top_k=hyperparams.get("top_k", 64),
            seed=seed,
        )
    return solve_independent_set(graph, backend, seed=seed, qubit_budget=qubit_budget)


def solve_hybrid(graph: nx.Graph, backend: str, preprocessing: str, seed: int, k: int,
                  qubit_budget: int, hyperparams: dict) -> frozenset:
    if preprocessing == "reduce":
        result = reduce_independent_set(graph)
        if result.kernel.number_of_nodes() == 0:
            return frozenset(result.safe_set) if hasattr(result, "safe_set") else frozenset()
        if result.kernel.number_of_nodes() > qubit_budget:
            raise ValueError(
                f"n_after_reduction={result.kernel.number_of_nodes()} still exceeds qubit_budget={qubit_budget} "
                f"after reduction; raise qubit_budget, or use preprocessing=decompose instead."
            )
        kernel_chosen = solve_quantum_direct(result.kernel, backend, seed, qubit_budget, hyperparams)
        return reconstruct_independent_set(kernel_chosen, result)

    if preprocessing == "decompose":
        selector = hyperparams.get("selector", "weight-dense")
        if selector == "community":
            return divide_by_community(
                graph, backend, seed=seed, qubit_budget=qubit_budget,
                dcqo_backend=hyperparams.get("dcqo_backend", "statevector"),
            )
        if backend == "qaoa-warm":
            return _decompose_with_custom_solver(
                graph, k, seed, selector,
                lambda q: warm_qaoa_solve_qubo(
                    q, seed=seed, p=hyperparams.get("p", 1),
                    max_evaluations=hyperparams.get("max_evaluations", 200),
                    top_k=hyperparams.get("top_k", 64),
                ))
        if backend == "dcqo":
            from qoregraph.solvers.dispatch import _require_dcqo

            _require_dcqo()

            from qoregraph.solvers.dcqo_solver import dcqo_solve_qubo

            return _decompose_with_custom_solver(
                graph, k, seed, selector,
                lambda q: dcqo_solve_qubo(
                    q,
                    total_time=hyperparams.get("dcqo_total_time", 2.0),
                    time_step=hyperparams.get("dcqo_time_step", 0.2),
                    backend=hyperparams.get("dcqo_backend", "statevector"),
                    mps_bond_dimension=hyperparams.get("mps_chi"),
                    top_k=hyperparams.get("top_k", 64),
                    seed=seed,
                ))
        return divide_and_conquer(graph, backend, k, selector=selector, seed=seed, qubit_budget=k)

    raise ValueError(f"unknown preprocessing {preprocessing!r}")


def _decompose_with_custom_solver(graph, k, seed, selector, qubo_solver_fn):
    """divide_and_conquer's own loop, generalised to accept a QUBO-in
    solver (qaoa-warm, dcqo) whose training/schedule hyperparameters
    are not part of the shared dispatcher's own signature."""
    from qoregraph.preconditioning.subgraphs import _SELECT
    from qoregraph.preconditioning.patch import boundary_conditioned_qubo

    full_qubo = reformulate(graph, "penalty")
    chosen = set(greedy_weight_independent_set(graph))
    remaining = set(graph.nodes)
    while remaining:
        sub = graph.subgraph(remaining)
        patch = _SELECT[selector](sub, min(k, len(remaining)))
        if not patch:
            break
        outside = set(graph.nodes) - patch
        fixed_x = {v: (1 if v in chosen else 0) for v in outside}
        patch_qubo = boundary_conditioned_qubo(full_qubo, patch, fixed_x)
        proposal = qubo_solver_fn(patch_qubo)
        candidate = (chosen - patch) | set(proposal)
        if full_qubo.evaluate(candidate) >= full_qubo.evaluate(chosen):
            chosen = candidate
        remaining -= patch
    return frozenset(chosen)


def run_one(cell: dict, qubit_budget: int, hyperparams: dict) -> dict:
    """1 (family, instance-or-params, mode, backend, ...) cell, solved,
    scored against the certified optimum, and returned as a
    RECORD_FIELDS-shaped row."""
    import time

    graph, name = load_graph(cell["family"], cell["instance"], cell["n"], cell["density"],
                              cell["param_seed"] if cell.get("param_seed") is not None else cell["seed"])
    n = graph.number_of_nodes()
    certified_optimum = sum(graph.nodes[v]["weight"] for v in highs_max_independent_set(graph))

    t0 = time.perf_counter()
    status = "ok"
    try:
        if cell["mode"] == "classical":
            raw = solve_classical_full(graph, cell["backend"], cell["seed"], hyperparams)
        elif cell["mode"] == "quantum":
            raw = solve_quantum_direct(graph, cell["backend"], cell["seed"], qubit_budget, hyperparams)
        else:
            raw = solve_hybrid(graph, cell["backend"], cell["preprocessing"], cell["seed"],
                                cell.get("k") or 16, qubit_budget, hyperparams)
    except (ValueError, RuntimeError) as exc:
        row = {**cell, "instance": name, "n": n, "m": graph.number_of_edges(),
               "certified_optimum": round(certified_optimum, 6), "status": f"refused: {exc}",
               "raw_feasible": "", "value": "", "ratio": "", "wallclock_s": round(time.perf_counter() - t0, 4)}
        row.pop("param_seed", None)
        row.pop("hyperparams", None)
        return row
    elapsed = time.perf_counter() - t0

    was_feasible = is_independent_set(graph, set(raw))
    repaired = repair_to_independent_set(graph, set(raw))
    value = sum(graph.nodes[v]["weight"] for v in repaired)
    ratio = approximation_ratio(value, certified_optimum)
    result = {**cell, "instance": name, "n": n, "m": graph.number_of_edges(),
              "certified_optimum": round(certified_optimum, 6), "status": status,
              "raw_feasible": was_feasible, "value": round(value, 6), "ratio": round(ratio, 6),
              "wallclock_s": round(elapsed, 4)}
    result.pop("param_seed", None)
    result.pop("hyperparams", None)
    return result


__all__ = [
    "ALL_BACKENDS", "ALL_MODES", "ALL_PREPROCESSING", "ALL_SELECTORS",
    "CLASSICAL_BACKENDS", "DIRECT_QUANTUM_BUDGET", "QUANTUM_BACKENDS", "RECORD_FIELDS",
    "load_graph", "run_one", "solve_classical_full", "solve_hybrid", "solve_quantum_direct",
]
