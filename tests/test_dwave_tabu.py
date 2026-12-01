"""Cross-checks for the D-Wave tabu search backend.

Same standard as test_anneal.py: dwave_tabu_solve is a heuristic and is
not asserted to always reach the optimum in general, but is checked
against the known optimum on instances small enough to know it, and
against the structural properties that must hold regardless (a valid
subset of vertices, reproducibility under a fixed seed).
"""

from __future__ import annotations

import networkx as nx
import pytest

from qoregraph.reduction.reduce import reduce_independent_set
from qoregraph.reduction.reformulate import penalty_qubo
from qoregraph.solvers.dwave_tabu import dwave_tabu_solve
from qoregraph.solvers.exact import exact_max_independent_set
from qoregraph.solvers.maxcut import maxcut_qubo


@pytest.mark.parametrize("seed", range(10))
def test_dwave_tabu_reaches_known_optimum_on_small_graphs(seed):
    g = nx.erdos_renyi_graph(12, 0.3, seed=seed)
    qubo = penalty_qubo(g)
    exact = exact_max_independent_set(g)
    result = dwave_tabu_solve(qubo, num_reads=20, seed=seed)
    assert result.value == pytest.approx(exact.value)


def test_dwave_tabu_handles_mixed_integer_and_fold_vertex_labels():
    """A kernel with at least 1 degree-2 fold carries both plain integer
    vertex labels and reduce.py's own ("__fold__", n) tuple labels in
    the same graph; this must not raise, regression-tested here because
    the sibling openjij backend's underlying library does raise on
    exactly this input (see test_openjij_solver.py)."""
    g = nx.erdos_renyi_graph(20, 0.15, seed=58)
    reduction = reduce_independent_set(g)
    assert any(isinstance(v, tuple) for v in reduction.kernel.nodes), "test needs a graph in which the degree-2 fold rule fires"
    qubo = penalty_qubo(reduction.kernel)
    result = dwave_tabu_solve(qubo, num_reads=10, seed=1)
    assert result.chosen <= frozenset(reduction.kernel.nodes)


def test_dwave_tabu_on_maxcut_qubo():
    g = nx.erdos_renyi_graph(10, 0.4, seed=3)
    qubo = maxcut_qubo(g)
    result = dwave_tabu_solve(qubo, num_reads=10, seed=1)
    assert result.chosen <= frozenset(g.nodes)
    assert result.value == pytest.approx(qubo.evaluate(result.chosen))


def test_dwave_tabu_is_reproducible_under_fixed_seed():
    g = nx.erdos_renyi_graph(10, 0.35, seed=1)
    qubo = penalty_qubo(g)
    first = dwave_tabu_solve(qubo, num_reads=10, seed=7)
    second = dwave_tabu_solve(qubo, num_reads=10, seed=7)
    assert first.chosen == second.chosen
    assert first.value == second.value


def test_dwave_tabu_on_empty_graph():
    g = nx.Graph()
    qubo = penalty_qubo(g)
    result = dwave_tabu_solve(qubo, num_reads=5, seed=1)
    assert result.chosen == frozenset()
    assert result.value == 0.0


def test_dwave_tabu_rejects_bad_budgets():
    g = nx.path_graph(4)
    qubo = penalty_qubo(g)
    with pytest.raises(ValueError, match="num_reads"):
        dwave_tabu_solve(qubo, num_reads=0)
    with pytest.raises(ValueError, match="timeout_ms"):
        dwave_tabu_solve(qubo, timeout_ms=0)


def test_dwave_tabu_result_is_always_a_valid_subset_of_vertices():
    g = nx.erdos_renyi_graph(9, 0.4, seed=4)
    qubo = penalty_qubo(g)
    result = dwave_tabu_solve(qubo, num_reads=10, seed=2)
    assert result.chosen <= set(g.nodes)
