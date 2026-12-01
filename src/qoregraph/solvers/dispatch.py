"""One dispatcher for every solver backend, so no comparison path can
treat a backend unevenly by construction.

Every route that solves an independent-set-family instance, the
no-reduction baseline and the reduce-then-solve pipeline alike, calls
solve_independent_set below; every route that solves a Max-Cut instance
calls solve_max_cut_side. A backend reachable from 1 path is therefore
reachable from every path, and a backend excluded from a path is
excluded here, once, with the reason stated beside the exclusion rather
than implied by an if-branch somewhere else. The 2 restrictions this
build carries, and their reasons:

- pi-gnn needs PyTorch, an optional dependency (pip install -e
 ".[gnn]"), so calling it without torch raises SolverUnavailableError
 with the install command, and the compare command's default solver set
 omits it so an unattended sweep never dies on a missing optional.
- vector-program exists for Max-Cut only, because it is a low-rank
 relaxation of the cut objective (Burer-Monteiro over the
 Goemans-Williamson SDP) and no analogous relaxation of the
 independent-set objective is implemented in this version.
- qaoa consumes 1 qubit per variable and refuses inputs above the
 qubit budget (SolverBudgetError, solvers/qaoa_solver.py), so the
 sweep defaults omit it: the no-reduction arm of a large instance
 exceeds the default budget, and an unattended sweep must not die on
 a stated contract. Naming it explicitly includes it, and the matrix
 records an over-budget cell as skipped rather than failing.
- qaoa-mps needs TeNPy, an optional dependency (pip install -e
 ".[tn]"), and shares qaoa's qubit-budget contract and error class,
 so it is excluded from the sweep defaults for both reasons at once;
 naming it explicitly includes it.
- paulicorr consumes about m^(1/k) qubits rather than m, so every
 committed instance fits the default budget and it is the 1
 budget-gated backend inside the sweep defaults; its budget check
 (the same SolverBudgetError) refuses only an instance no compression
 order up to 6 can hold, recorded as a skipped cell. jax is a direct
 dependency of this package since the backend landed.

Both functions return a raw candidate, before repair, so the caller
times and credits the repair stage separately; feasibility comes from the
caller's repair call. greedy and highs
already return feasible sets by construction, so repair on those is a
maximality pass, which is itself part of the accounting rather
than a redundancy.

Solver taxonomy, used by the compare command to decide how many seeds a
backend needs: DETERMINISTIC_SOLVERS return the same answer for the
same input regardless of seed, so 1 run each suffices and repeating
them would only pad the table; every other backend is stochastic and is
reported over a seed sweep.
"""

from __future__ import annotations

import networkx as nx

from qoregraph.coverage import coverage_qubo
from qoregraph.parameters import DEFAULT_QUBIT_BUDGET, QAOA_DECODE_TOP_K, QAOA_SOLVER_DEPTH, QAOA_TRAIN_MAX_EVALUATIONS
from qoregraph.problems.classes import DCQO_AVAILABLE, _with_dcqo
from qoregraph.reduction.reformulate import reformulate
from qoregraph.solvers.baselines import (
    greedy_independent_set,
    greedy_weight_independent_set,
    highs_max_coverage,
    highs_max_independent_set,
)
from qoregraph.solvers.dwave_tabu import dwave_tabu_solve
from qoregraph.solvers.maxcut import local_search_max_cut, maxcut_qubo, vector_program_max_cut
from qoregraph.solvers.openjij_solver import openjij_anneal



def _require_dcqo() -> None:
    """Stop with a plain message where the DCQO modules are not installed."""
    if not DCQO_AVAILABLE:
        raise ValueError("solver 'dcqo' is not available in this installation")


IS_SOLVERS = _with_dcqo(("brute-force", "greedy", "greedy-weight", "highs", "dwave-tabu", "openjij-sa", "openjij-sqa", "pi-gnn", "qaoa", "qaoa-warm", "qaoa-layerwise", "dcqo", "adapt-qaoa", "qaoa-mps", "paulicorr"))
MAXCUT_SOLVERS = _with_dcqo(("brute-force", "local-search", "highs", "vector-program", "dwave-tabu", "openjij-sa", "openjij-sqa", "pi-gnn", "qaoa", "qaoa-layerwise", "dcqo", "adapt-qaoa", "qaoa-mps", "paulicorr"))
COVERAGE_SOLVERS = _with_dcqo(("brute-force", "highs", "dwave-tabu", "openjij-sa", "openjij-sqa", "qaoa", "qaoa-layerwise", "dcqo", "adapt-qaoa", "qaoa-mps", "paulicorr"))
QUBO_SOLVERS = ("dwave-tabu", "openjij-sa", "openjij-sqa")
ML_SOLVERS = ("pi-gnn",)
DETERMINISTIC_SOLVERS = _with_dcqo(("brute-force", "greedy", "greedy-weight", "highs", "dcqo", "adapt-qaoa", "qaoa-layerwise"))

# The default solver sets for an unattended sweep: every backend that a
# plain pip install -e ".[dev]" provides, per problem family. pi-gnn is
# added explicitly by a caller who has installed the optional gnn extra.
ALWAYS_INSTALLED_IS_SOLVERS = ("greedy", "greedy-weight", "highs", "dwave-tabu", "openjij-sa", "openjij-sqa", "paulicorr")
ALWAYS_INSTALLED_MAXCUT_SOLVERS = ("local-search", "vector-program", "dwave-tabu", "openjij-sa", "openjij-sqa", "paulicorr")
ALWAYS_INSTALLED_COVERAGE_SOLVERS = ("highs", "dwave-tabu", "openjij-sa", "openjij-sqa", "paulicorr")


class SolverUnavailableError(RuntimeError):
    """A named backend exists but its optional dependency is not installed."""


def _qubo_solve(qubo, solver: str, seed: int):
    """Run whichever QUBO sampler solver names; returns the sampler's
    result object (.chosen,.value)."""
    if solver == "dwave-tabu":
        return dwave_tabu_solve(qubo, seed=seed)
    method = "SA" if solver == "openjij-sa" else "SQA"
    return openjij_anneal(qubo, method=method, seed=seed)


def _pi_gnn_decode(graph: nx.Graph, qubo, seed: int) -> frozenset:
    """Train PI-GNN on graph with this instance's own qubo and return the
    decoded candidate.

    The try/except wraps the actual call, not the import of pi_gnn_solve
    itself: gnn_baseline.py imports torch lazily inside pi_gnn_solve's
    own body, specifically so importing this module does not require
    torch at all; only calling this function does. Wrapping the plain
    import line instead would never catch anything, since that import
    succeeds whether torch is present or not, a real defect caught in an
    earlier draft before being fixed here.
    """
    from qoregraph.solvers.gnn_baseline import pi_gnn_solve

    try:
        return pi_gnn_solve(graph, qubo, seed=seed).decoded
    except ImportError as exc:
        raise SolverUnavailableError(
            "pi-gnn needs PyTorch, an optional dependency: "
            'pip install -e ".[gnn]" (or plain "pip install torch") and try again'
        ) from exc


def _mps_solve(qubo, seed: int, qubit_budget: int | None, engine: str = "numpy") -> frozenset:
    """Run the qaoa-mps backend on qubo, converting a missing TeNPy into
    SolverUnavailableError with the install command.

    The try/except wraps the actual call for the same reason
    _pi_gnn_decode's does: mps_solver.py reaches TeNPy lazily inside the
    call, so only calling it can raise ImportError. engine is qaoa-mps's
    own "numpy" (TeNPy) or "aer" (Qiskit Aer's MPS-backed Estimator)
    choice, forwarded unchanged to mps_qaoa_solve_qubo.
    """
    from qoregraph.solvers.mps_solver import mps_qaoa_solve_qubo

    try:
        return mps_qaoa_solve_qubo(qubo, seed=seed, qubit_budget=qubit_budget, engine=engine)
    except ImportError as exc:
        raise SolverUnavailableError(
            "qaoa-mps needs TeNPy, an optional dependency: "
            'pip install -e ".[tn]" (or plain "pip install physics-tenpy") and try again'
        ) from exc


def _paulicorr_solve(qubo, seed: int, qubit_budget: int | None) -> frozenset:
    """Run the paulicorr backend on qubo; a missing jax surfaces as
    SolverUnavailableError from the solver module itself, re-raised here
    under this module's own class so callers catch 1 type."""
    from qoregraph.solvers.paulicorr_solver import SolverUnavailableError as _Unavailable
    from qoregraph.solvers.paulicorr_solver import paulicorr_solve_qubo

    try:
        return paulicorr_solve_qubo(qubo, seed=seed, qubit_budget=qubit_budget)
    except _Unavailable as exc:  # pragma: no cover (jax is a direct dependency)
        raise SolverUnavailableError(str(exc)) from exc


def solve_independent_set(
    graph: nx.Graph,
    solver: str,
    seed: int,
    qubit_budget: int | None = None,
    dcqo_backend: str = "statevector",
    engine: str = "numpy",
    dcqo_method: str = "local_y",
    mps_bond_dimension: int | None = 8,
    budget: int | None = None,
) -> frozenset:
    """Return a raw independent-set candidate on graph from the named
    backend, before repair.

    graph is the graph the independent set is sought on; for a clique
    problem the caller has already taken the complement, and for the
    pipeline the caller passes the reduced kernel. QUBO backends solve
    the penalty reformulation, because the penalty route encodes the
    independence constraint the sampler must be pushed to respect; the
    profit route stays available through reformulation-gap, where the 2
    routes are the object of study rather than a means.

    dcqo_backend selects solver="dcqo"'s Aer simulation method
    ("statevector" or "mps"); every other solver ignores it. engine
    selects "numpy" or "aer" execution for qaoa, qaoa-layerwise,
    adapt-qaoa, and qaoa-mps; every other solver ignores it. dcqo_method
    selects solver="dcqo"'s counterdiabatic ansatz; every other solver
    ignores it. budget, when given, is solved exactly for solver="highs"
    (a genuine cardinality constraint added to its own MILP); every
    other solver ignores it here and is instead repaired to budget
    downstream (reduction.repair.repair_to_independent_set_with_budget),
    since none of them has a budget-aware route of its own.

    Raises
    ------
    ValueError
        If solver is not one of IS_SOLVERS.
    SolverUnavailableError
        If solver names pi-gnn and torch is not installed.
    """
    if graph.number_of_nodes() == 0:
        return frozenset()
    if solver == "brute-force":
        from qoregraph.solvers.exact import exact_max_independent_set

        return exact_max_independent_set(graph).vertices
    if solver == "greedy":
        return greedy_independent_set(graph)
    if solver == "greedy-weight":
        return greedy_weight_independent_set(graph)
    if solver == "highs":
        return highs_max_independent_set(graph, budget=budget)
    if solver in QUBO_SOLVERS:
        qubo = reformulate(graph, "penalty")
        result = _qubo_solve(qubo, solver, seed)
        return qubo.decode_independent_set(result.chosen)
    if solver in ML_SOLVERS:
        qubo = reformulate(graph, "penalty")
        return _pi_gnn_decode(graph, qubo, seed)
    if solver in ("qaoa", "qaoa-layerwise"):
        from qoregraph.solvers.qaoa_solver import qaoa_solve_qubo

        qubo = reformulate(graph, "penalty")
        chosen = qaoa_solve_qubo(
            qubo,
            seed=seed,
            qubit_budget=qubit_budget,
            training="layerwise" if solver == "qaoa-layerwise" else "joint",
            engine=engine,
        )
        return qubo.decode_independent_set(chosen)
    if solver == "qaoa-warm":
        from qoregraph.solvers.circuit_backend import check_qubit_budget
        from qoregraph.solvers.warm_start_qaoa_solver import warm_qaoa_solve_qubo

        qubo = reformulate(graph, "penalty")
        check_qubit_budget(len(qubo.vertices), DEFAULT_QUBIT_BUDGET if qubit_budget is None else qubit_budget, "qaoa-warm")
        chosen = warm_qaoa_solve_qubo(qubo, p=QAOA_SOLVER_DEPTH, seed=seed, max_evaluations=QAOA_TRAIN_MAX_EVALUATIONS, top_k=QAOA_DECODE_TOP_K, engine=engine)
        return qubo.decode_independent_set(chosen)
    if solver == "dcqo":
        _require_dcqo()
        from qoregraph.solvers.dcqo_solver import dcqo_solve_qubo

        qubo = reformulate(graph, "penalty")
        chosen = dcqo_solve_qubo(
            qubo,
            qubit_budget=qubit_budget,
            backend=dcqo_backend,
            seed=seed,
            method=dcqo_method,
            mps_bond_dimension=mps_bond_dimension,
        )
        return qubo.decode_independent_set(chosen)
    if solver == "adapt-qaoa":
        from qoregraph.solvers.adapt_solver import adapt_solve_qubo

        qubo = reformulate(graph, "penalty")
        chosen = adapt_solve_qubo(qubo, qubit_budget=qubit_budget, engine=engine)
        return qubo.decode_independent_set(chosen)
    if solver == "qaoa-mps":
        qubo = reformulate(graph, "penalty")
        chosen = _mps_solve(qubo, seed, qubit_budget, engine=engine)
        return qubo.decode_independent_set(chosen)
    if solver == "paulicorr":
        qubo = reformulate(graph, "penalty")
        return qubo.decode_independent_set(_paulicorr_solve(qubo, seed, qubit_budget))
    raise ValueError(f"solver must be one of {IS_SOLVERS}, got {solver!r}")


def solve_max_cut_side(
    graph: nx.Graph,
    solver: str,
    seed: int,
    qubit_budget: int | None = None,
    dcqo_backend: str = "statevector",
    engine: str = "numpy",
    dcqo_method: str = "local_y",
    mps_bond_dimension: int | None = 8,
) -> frozenset:
    """Return one side of a cut of graph from the named backend.

    Every bitstring is a feasible cut, so there is no repair stage to
    separate; the returned side is the answer. "highs" is accepted here
    for interface evenness with the independent-set family, and, since
    no MILP formulation of Max-Cut is implemented in this version, it
    runs local search with the exact-engine fallback left to
    pipeline.solve, which owns the size cap; see pipeline._solve_maxcut.

    dcqo_backend selects solver="dcqo"'s Aer simulation method
    ("statevector" or "mps"); every other solver ignores it. engine and
    dcqo_method carry the same meaning as in solve_independent_set.

    Raises
    ------
    ValueError
        If solver is not one of MAXCUT_SOLVERS.
    SolverUnavailableError
        If solver names pi-gnn and torch is not installed.
    """
    if solver == "brute-force":
        from qoregraph.solvers.exact import exact_max_cut

        return exact_max_cut(graph)[0]
    if solver in ("local-search", "highs"):
        return local_search_max_cut(graph, seed=seed)
    if solver == "vector-program":
        return vector_program_max_cut(graph, seed=seed)
    if solver in QUBO_SOLVERS:
        return _qubo_solve(maxcut_qubo(graph), solver, seed).chosen
    if solver in ML_SOLVERS:
        return _pi_gnn_decode(graph, maxcut_qubo(graph), seed)
    if solver in ("qaoa", "qaoa-layerwise"):
        from qoregraph.solvers.qaoa_solver import qaoa_solve_qubo

        return qaoa_solve_qubo(
            maxcut_qubo(graph),
            seed=seed,
            qubit_budget=qubit_budget,
            training="layerwise" if solver == "qaoa-layerwise" else "joint",
            engine=engine,
        )
    if solver == "dcqo":
        _require_dcqo()
        from qoregraph.solvers.dcqo_solver import dcqo_solve_qubo

        return dcqo_solve_qubo(
            maxcut_qubo(graph),
            qubit_budget=qubit_budget,
            backend=dcqo_backend,
            seed=seed,
            method=dcqo_method,
            mps_bond_dimension=mps_bond_dimension,
        )
    if solver == "adapt-qaoa":
        from qoregraph.solvers.adapt_solver import adapt_solve_qubo

        return adapt_solve_qubo(maxcut_qubo(graph), qubit_budget=qubit_budget, engine=engine)
    if solver == "qaoa-mps":
        return _mps_solve(maxcut_qubo(graph), seed, qubit_budget, engine=engine)
    if solver == "paulicorr":
        return _paulicorr_solve(maxcut_qubo(graph), seed, qubit_budget)
    raise ValueError(f"solver must be one of {MAXCUT_SOLVERS}, got {solver!r}")


def solve_coverage(
    graph: nx.Graph,
    budget: int,
    solver: str,
    seed: int,
    qubit_budget: int | None = None,
    dcqo_backend: str = "statevector",
    engine: str = "numpy",
    dcqo_method: str = "local_y",
    mps_bond_dimension: int | None = 8,
) -> frozenset:
    """Return a raw budgeted-maximum-coverage candidate on graph from
    the named backend, before repair (reduction/repair.repair_to_budget).

    "highs" runs the exact McCormick-linearised MILP directly
    (solvers/baselines.highs_max_coverage), not a QUBO sample, the same
    exact-bar role it plays for the independent-set family. Every
    QUBO-sampling and circuit backend solves qoregraph.coverage.
    coverage_qubo(graph, budget), whose penalty term couples every
    vertex pair, not only graph edges (coverage.py's own docstring
    derives why); a caller choosing qaoa-mps or backend="mps" on dcqo
    for this engine specifically is choosing a tensor-network method on
    a densely-coupled Hamiltonian, available for interface evenness
    with the other 2 engines, not because the coupling structure favours
    it. No greedy or pi-gnn baseline is offered for this engine; only
    the exact MILP and the existing QUBO/circuit backends are wired,
    which is a stated scope decision, not an oversight.

    dcqo_backend selects solver="dcqo"'s Aer simulation method
    ("statevector" or "mps"); every other solver ignores it. engine and
    dcqo_method carry the same meaning as in solve_independent_set.

    Raises
    ------
    ValueError
        If solver is not one of COVERAGE_SOLVERS, or budget is not a
        positive integer.
    SolverUnavailableError
        If solver names qaoa-mps and TeNPy is not installed.
    """
    if graph.number_of_nodes() == 0:
        return frozenset()
    if solver == "brute-force":
        from qoregraph.solvers.exact import exact_max_coverage

        return exact_max_coverage(graph, budget).vertices
    if solver == "highs":
        return highs_max_coverage(graph, budget)
    qubo = coverage_qubo(graph, budget)
    if solver in QUBO_SOLVERS:
        result = _qubo_solve(qubo, solver, seed)
        return frozenset(result.chosen)
    if solver in ("qaoa", "qaoa-layerwise"):
        from qoregraph.solvers.qaoa_solver import qaoa_solve_qubo

        return qaoa_solve_qubo(
            qubo,
            seed=seed,
            qubit_budget=qubit_budget,
            training="layerwise" if solver == "qaoa-layerwise" else "joint",
            engine=engine,
        )
    if solver == "dcqo":
        _require_dcqo()
        from qoregraph.solvers.dcqo_solver import dcqo_solve_qubo

        return dcqo_solve_qubo(
            qubo,
            qubit_budget=qubit_budget,
            backend=dcqo_backend,
            seed=seed,
            method=dcqo_method,
            mps_bond_dimension=mps_bond_dimension,
        )
    if solver == "adapt-qaoa":
        from qoregraph.solvers.adapt_solver import adapt_solve_qubo

        return adapt_solve_qubo(qubo, qubit_budget=qubit_budget, engine=engine)
    if solver == "qaoa-mps":
        return _mps_solve(qubo, seed, qubit_budget, engine=engine)
    if solver == "paulicorr":
        return _paulicorr_solve(qubo, seed, qubit_budget)
    raise ValueError(f"solver must be one of {COVERAGE_SOLVERS}, got {solver!r}")


__all__ = [
    "ALWAYS_INSTALLED_COVERAGE_SOLVERS",
    "ALWAYS_INSTALLED_IS_SOLVERS",
    "ALWAYS_INSTALLED_MAXCUT_SOLVERS",
    "COVERAGE_SOLVERS",
    "DETERMINISTIC_SOLVERS",
    "IS_SOLVERS",
    "MAXCUT_SOLVERS",
    "ML_SOLVERS",
    "QUBO_SOLVERS",
    "SolverUnavailableError",
    "solve_coverage",
    "solve_independent_set",
    "solve_max_cut_side",
]
