"""Cross-checks for the circuit-budget module.

Gate counts are checked as exact closed forms against hand counts on
small named graphs, not only "runs without error"; the two-qubit depth
is checked against Vizing's theorem (between the maximum degree and 1
more than it), which is a real structural bound, not a chosen
tolerance.
"""

from __future__ import annotations

import networkx as nx
import pytest

from qoregraph.quantum.budget import CircuitBudget, circuit_budget, edge_colouring_rounds
from qoregraph.solvers.maxcut import maxcut_qubo
from qoregraph.reduction.reformulate import penalty_qubo, profit_cover_weighted_qubo

# --- edge_colouring_rounds, checked against Vizing's theorem ----------------


def test_edge_colouring_rounds_empty_graph_is_zero():
    g = nx.Graph()
    g.add_nodes_from(range(4))
    assert edge_colouring_rounds(g) == 0


def test_edge_colouring_rounds_triangle_needs_3():
    """K3 is an odd cycle: its chromatic index is 3, 1 above the maximum
    degree of 2, the Vizing "class 2" case, not the "class 1" case a
    naive max-degree guess would assume."""
    g = nx.cycle_graph(3)
    assert edge_colouring_rounds(g) == 3


def test_edge_colouring_rounds_path_needs_max_degree():
    """P4 is bipartite: by Konig's theorem its chromatic index equals its
    maximum degree exactly, the Vizing "class 1" case."""
    g = nx.path_graph(4)
    assert edge_colouring_rounds(g) == max(dict(g.degree()).values())


@pytest.mark.parametrize("seed", range(8))
def test_edge_colouring_rounds_respects_vizings_theorem(seed):
    g = nx.erdos_renyi_graph(12, 0.4, seed=seed)
    if g.number_of_edges() == 0:
        return
    max_degree = max(dict(g.degree()).values())
    rounds = edge_colouring_rounds(g)
    assert max_degree <= rounds <= max_degree + 1


# --- circuit_budget, exact gate-count closed forms ---------------------------


def test_circuit_budget_rejects_p_below_1():
    g = nx.path_graph(3)
    with pytest.raises(ValueError, match="p must be at least 1"):
        circuit_budget(g, p=0)


def test_circuit_budget_on_a_graph_directly_triangle_p1():
    g = nx.cycle_graph(3)  # 3 vertices, 3 edges, edge-colouring rounds = 3
    budget = circuit_budget(g, p=1)
    assert budget.qubits == 3
    assert budget.edges == 3
    assert budget.two_qubit_gates == 2 * 3 * 1
    assert budget.one_qubit_gates == 3 + 1 * (2 * 3)
    assert budget.two_qubit_depth == 2 * 3 * 1


def test_circuit_budget_scales_linearly_with_p():
    g = nx.erdos_renyi_graph(10, 0.3, seed=1)
    b1 = circuit_budget(g, p=1)
    b3 = circuit_budget(g, p=3)
    assert b3.two_qubit_gates == 3 * b1.two_qubit_gates
    assert b3.two_qubit_depth == 3 * b1.two_qubit_depth
    # one_qubit_gates carries a fixed +n term (the initial Hadamard layer)
    # that does not scale with p, so only the per-layer part triples.
    per_layer = 2 * b1.qubits
    assert b3.one_qubit_gates == b1.qubits + 3 * per_layer


def test_circuit_budget_qubit_count_matches_graph_size():
    g = nx.erdos_renyi_graph(15, 0.2, seed=2)
    budget = circuit_budget(g, p=2)
    assert budget.qubits == g.number_of_nodes()
    assert budget.edges == g.number_of_edges()


# --- circuit_budget, from a built QUBO, matches the graph entry point -------


@pytest.mark.parametrize("route_qubo", [penalty_qubo, profit_cover_weighted_qubo])
def test_circuit_budget_from_qubo_matches_from_graph(route_qubo):
    """penalty_qubo and profit_cover_weighted_qubo both carry exactly 1 quadratic term
    per graph edge (reformulate.py's own construction), so the budget
    computed from either QUBO must match the budget computed directly
    from the graph, edge for edge."""
    g = nx.erdos_renyi_graph(9, 0.35, seed=3)
    qubo = route_qubo(g)
    from_qubo = circuit_budget(qubo, p=2)
    from_graph = circuit_budget(g, p=2)
    assert from_qubo.qubits == from_graph.qubits
    assert from_qubo.edges == from_graph.edges
    assert from_qubo.two_qubit_gates == from_graph.two_qubit_gates


def test_circuit_budget_from_maxcut_qubo():
    g = nx.erdos_renyi_graph(6, 0.5, seed=4)
    qubo = maxcut_qubo(g)
    budget = circuit_budget(qubo, p=1)
    assert budget.qubits == g.number_of_nodes()
    assert budget.edges == g.number_of_edges()


# --- CircuitBudget.fits -------------------------------------------------


def test_fits_reports_whether_the_qubit_count_is_within_budget():
    g = nx.erdos_renyi_graph(20, 0.1, seed=5)
    budget = circuit_budget(g, p=1)
    assert budget.fits(g.number_of_nodes())
    assert budget.fits(g.number_of_nodes() + 1)
    assert not budget.fits(g.number_of_nodes() - 1)


def test_circuit_budget_is_frozen_dataclass():
    budget = CircuitBudget(qubits=1, p=1, one_qubit_gates=1, two_qubit_gates=0, two_qubit_depth=0, edges=0)
    with pytest.raises(AttributeError):
        budget.qubits = 2
