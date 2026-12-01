"""Tests for qoregraph.solvers.dispatch: the even-treatment guarantee.

Every backend the package advertises is exercised here through the one
shared entry point, on the same small graph, and its repaired answer is
checked feasible by the same independent check_solution the CLI's check
command uses. A backend that later becomes unreachable from this entry,
or starts returning an infeasible candidate repair cannot fix, fails
here rather than surfacing as a silently missing column in someone's
comparison.
"""

from __future__ import annotations

import networkx as nx
import pytest

from qoregraph.check import check_solution
from qoregraph.reduction.repair import repair_to_independent_set
from qoregraph.solvers.dispatch import (
    ALWAYS_INSTALLED_IS_SOLVERS,
    ALWAYS_INSTALLED_MAXCUT_SOLVERS,
    DETERMINISTIC_SOLVERS,
    IS_SOLVERS,
    MAXCUT_SOLVERS,
    solve_coverage,
    solve_independent_set,
    solve_max_cut_side,
)
from qoregraph.solvers.exact import exact_max_independent_set
from qoregraph.problems.classes import DCQO_AVAILABLE


requires_dcqo = pytest.mark.skipif(not DCQO_AVAILABLE, reason="the DCQO modules are not installed")


def _graph() -> nx.Graph:
    return nx.erdos_renyi_graph(12, 0.3, seed=3)


@pytest.mark.parametrize("solver", ALWAYS_INSTALLED_IS_SOLVERS)
def test_every_installed_is_backend_yields_a_feasible_repaired_set(solver):
    graph = _graph()
    raw = solve_independent_set(graph, solver, seed=1)
    repaired = repair_to_independent_set(graph, raw)
    result = check_solution(graph, "maxis", repaired)
    assert result.feasible
    assert result.maximal


def test_exact_backend_matches_the_bitmask_reference():
    graph = _graph()
    raw = solve_independent_set(graph, "highs", seed=1)
    repaired = repair_to_independent_set(graph, raw)
    reference = exact_max_independent_set(graph)
    assert len(repaired) == len(reference.vertices)


@pytest.mark.parametrize("solver", [s for s in ALWAYS_INSTALLED_MAXCUT_SOLVERS])
def test_every_installed_maxcut_backend_yields_a_valid_side(solver):
    graph = nx.erdos_renyi_graph(10, 0.4, seed=2)
    side = solve_max_cut_side(graph, solver, seed=1)
    assert side <= frozenset(graph.nodes)


def test_unknown_is_solver_is_rejected_with_the_allowed_set_named():
    with pytest.raises(ValueError, match="greedy"):
        solve_independent_set(_graph(), "no-such-solver", seed=1)


def test_unknown_maxcut_solver_is_rejected_with_the_allowed_set_named():
    with pytest.raises(ValueError, match="local-search"):
        solve_max_cut_side(_graph(), "no-such-solver", seed=1)


def test_empty_graph_returns_the_empty_set_for_every_backend():
    empty = nx.Graph()
    for solver in ALWAYS_INSTALLED_IS_SOLVERS:
        assert solve_independent_set(empty, solver, seed=1) == frozenset()


def test_solver_taxonomy_is_consistent():
    # Every advertised name sits in exactly the sets that describe it,
    # so the compare command's seed policy cannot drift from the lists.
    for solver in DETERMINISTIC_SOLVERS:
        assert solver in IS_SOLVERS
    for solver in ALWAYS_INSTALLED_IS_SOLVERS:
        assert solver in IS_SOLVERS
    for solver in ALWAYS_INSTALLED_MAXCUT_SOLVERS:
        assert solver in MAXCUT_SOLVERS
    assert "pi-gnn" in IS_SOLVERS and "pi-gnn" not in ALWAYS_INSTALLED_IS_SOLVERS
    assert "vector-program" in MAXCUT_SOLVERS and "vector-program" not in IS_SOLVERS


def test_deterministic_backends_ignore_the_seed():
    graph = _graph()
    for solver in DETERMINISTIC_SOLVERS:
        first = solve_independent_set(graph, solver, seed=1)
        second = solve_independent_set(graph, solver, seed=99)
        assert first == second


def test_engine_tuples_agree():
    """QAOA_ENGINES, ADAPT_ENGINES, and MPS_ENGINES must name the same
    valid set, since run.py's own --simulator resolver checks a value
    against only 1 of them and assumes the other 2 agree."""
    from qoregraph.solvers.adapt_solver import ADAPT_ENGINES
    from qoregraph.solvers.mps_solver import MPS_ENGINES
    from qoregraph.solvers.qaoa_solver import QAOA_ENGINES

    assert QAOA_ENGINES == ADAPT_ENGINES == MPS_ENGINES


def test_engine_reaches_qaoa_solve_qubo(monkeypatch):
    """Regression for engine being accepted by solve_independent_set but
    silently not forwarded to the qaoa backend underneath it."""
    captured = {}

    def fake_qaoa_solve_qubo(qubo, **kwargs):
        captured.update(kwargs)
        return frozenset()

    monkeypatch.setattr("qoregraph.solvers.qaoa_solver.qaoa_solve_qubo", fake_qaoa_solve_qubo)
    solve_independent_set(_graph(), "qaoa", seed=1, engine="aer")
    assert captured.get("engine") == "aer"


@requires_dcqo
def test_dcqo_method_reaches_dcqo_solve_qubo(monkeypatch):
    """Regression for dcqo_method being accepted by solve_independent_set
    but silently not forwarded to the dcqo backend underneath it."""
    captured = {}

    def fake_dcqo_solve_qubo(qubo, **kwargs):
        captured.update(kwargs)
        return frozenset()

    monkeypatch.setattr("qoregraph.solvers.dcqo_solver.dcqo_solve_qubo", fake_dcqo_solve_qubo)
    solve_independent_set(_graph(), "dcqo", seed=1, dcqo_method="full_yz")
    assert captured.get("method") == "full_yz"


def test_engine_reaches_adapt_solve_qubo_on_coverage(monkeypatch):
    """The same regression as above, checked on the coverage engine
    specifically, since solve_coverage is a separate function with its
    own call sites, not a shared branch with solve_independent_set."""
    captured = {}

    def fake_adapt_solve_qubo(qubo, **kwargs):
        captured.update(kwargs)
        return frozenset()

    monkeypatch.setattr("qoregraph.solvers.adapt_solver.adapt_solve_qubo", fake_adapt_solve_qubo)
    solve_coverage(_graph(), budget=2, solver="adapt-qaoa", seed=1, engine="aer")
    assert captured.get("engine") == "aer"


@requires_dcqo
def test_mps_bond_dimension_reaches_dcqo_solve_qubo(monkeypatch):
    """Regression: mps_bond_dimension is accepted by solve_independent_set
    but must actually be forwarded to the dcqo backend underneath it,
    the same defect class as engine and dcqo_method before this fix."""
    captured = {}

    def fake_dcqo_solve_qubo(qubo, **kwargs):
        captured.update(kwargs)
        return frozenset()

    monkeypatch.setattr("qoregraph.solvers.dcqo_solver.dcqo_solve_qubo", fake_dcqo_solve_qubo)
    solve_independent_set(_graph(), "dcqo", seed=1, mps_bond_dimension=32)
    assert captured.get("mps_bond_dimension") == 32


@pytest.mark.parametrize("problem", ["maxis", "mwis", "minvc", "maxcl", "maxcut"])
def test_brute_force_matches_highs_or_the_exact_engine(problem):
    """brute-force is the reference of the menu: on a small graph it must
    reach the same optimum as HiGHS (independent-set family) or the exact
    engine (Max-Cut)."""
    from qoregraph.pipeline import solve
    from qoregraph.problems.instances import assign_synthetic_weights

    graph = nx.erdos_renyi_graph(12, 0.35, seed=4)
    if problem in ("mwis", "mwcl"):
        assign_synthetic_weights(graph, weight_seed=2)
    reference = solve(graph, problem, solver="highs", seed=1, reduce=False).value
    assert solve(graph, problem, solver="brute-force", seed=1, reduce=False).value == pytest.approx(reference)


def test_brute_force_matches_highs_on_budgeted_coverage():
    from qoregraph.pipeline import solve

    graph = nx.erdos_renyi_graph(10, 0.4, seed=3)
    exact = solve(graph, "maxcover", solver="highs", seed=1, budget=3).value
    assert solve(graph, "maxcover", solver="brute-force", seed=1, budget=3).value == pytest.approx(exact)


def test_qaoa_warm_returns_a_feasible_independent_set_and_respects_the_budget():
    from qoregraph.graphs import is_independent_set
    from qoregraph.solvers.circuit_backend import SolverBudgetError

    graph = nx.erdos_renyi_graph(8, 0.4, seed=2)
    side = solve_independent_set(graph, "qaoa-warm", seed=1)
    assert is_independent_set(graph, side)
    with pytest.raises(SolverBudgetError):
        solve_independent_set(nx.path_graph(10), "qaoa-warm", seed=1, qubit_budget=4)
