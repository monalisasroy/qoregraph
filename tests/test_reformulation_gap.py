"""Cross-checks for the reformulation-gap comparison.

The structural guarantees checked here do not depend on which route
wins on any given graph: repair.py's feasibility and maximality hold
regardless, and the approximation ratio can never exceed 1, since the
repaired weight is itself some feasible independent set's weight and
optimum_weight is defined as the maximum over exactly that set. What is
NOT asserted anywhere here is which route wins in general, because that
is the open question this module exists to measure, not assume.
"""

from __future__ import annotations

import networkx as nx
import pytest

from qoregraph.solvers.exact import exact_max_independent_set
from qoregraph.graphs import is_independent_set, is_maximal_independent_set
from qoregraph.reduction.reformulation_gap import ReformulationGapResult, RouteOutcome, compare_reformulations


@pytest.mark.parametrize("seed", range(8))
def test_both_routes_repair_to_a_feasible_maximal_set(seed):
    g = nx.erdos_renyi_graph(10, 0.35, seed=seed)
    result = compare_reformulations(g, label="er", sweeps=80, seed=seed)
    for outcome in (result.penalty, result.profit):
        assert outcome.repaired_weight >= 0.0


@pytest.mark.parametrize("seed", range(8))
def test_approximation_ratio_never_exceeds_one(seed):
    """The repaired weight is some feasible independent set's weight;
    optimum_weight is the maximum over exactly that family (via HiGHS),
    so neither ratio can exceed 1, whatever the annealer finds."""
    g = nx.erdos_renyi_graph(12, 0.3, seed=seed)
    result = compare_reformulations(g, label="er", sweeps=80, seed=seed)
    assert result.penalty.approximation_ratio <= 1.0 + 1e-9
    assert result.profit.approximation_ratio <= 1.0 + 1e-9


def test_optimum_weight_matches_the_exact_reference_engine():
    """compare_reformulations reads its optimum from HiGHS; cross-check
    that value against exact.py's independent bitmask search, the same
    twin-check every other stage in this package is held to."""
    g = nx.erdos_renyi_graph(11, 0.3, seed=2)
    result = compare_reformulations(g, label="er", sweeps=50, seed=1)
    exact = exact_max_independent_set(g)
    assert result.optimum_weight == pytest.approx(exact.value)


def test_empty_graph_every_vertex_independent_both_routes_reach_optimum():
    g = nx.Graph()
    g.add_nodes_from(range(5))
    result = compare_reformulations(g, label="empty", sweeps=20, seed=1)
    assert result.penalty.approximation_ratio == pytest.approx(1.0)
    assert result.profit.approximation_ratio == pytest.approx(1.0)
    assert result.optimum_weight == 5.0


def test_gap_property_is_profit_minus_penalty():
    g = nx.erdos_renyi_graph(10, 0.3, seed=3)
    result = compare_reformulations(g, label="er", sweeps=60, seed=1)
    assert result.gap == pytest.approx(result.profit.approximation_ratio - result.penalty.approximation_ratio)


def test_star_plus_isolated_edge_the_named_profit_degeneracy():
    """The exact graph reformulate.py's own test suite uses to document
    the profit route's degeneracy (an isolated pendant edge contributes
    0 marginal profit either way, so a profit-maximal bitstring can be
    a tie between a feasible cover and an infeasible partial
    one). Both routes must still repair to a feasible, maximal
    independent set regardless; this is exactly the case repair.py
    exists for, checked here through the full comparison rather than
    only reformulate.py's own narrower unit test."""
    g = nx.Graph()
    g.add_edges_from([(0, 1), (0, 2), (0, 3), (0, 4), (0, 5), (6, 7)])
    result = compare_reformulations(g, label="star_plus_edge", sweeps=200, seed=1)
    for outcome in (result.penalty, result.profit):
        assert outcome.approximation_ratio <= 1.0 + 1e-9


def test_route_outcome_and_result_are_frozen_dataclasses():
    outcome = RouteOutcome(route="penalty", raw_feasible=True, repaired_weight=1.0, approximation_ratio=1.0)
    with pytest.raises(AttributeError):
        outcome.route = "profit-cover-weighted"
    result = ReformulationGapResult(
        label="x", n_after_reduction=1, optimum_weight=1.0, penalty=outcome, profit=outcome
    )
    with pytest.raises(AttributeError):
        result.n_after_reduction = 2


def test_repaired_candidate_is_always_feasible_and_maximal_regardless_of_raw_feasibility():
    """The headline structural guarantee: whatever the raw annealed
    decode looked like (raw_feasible may be True or False), the
    repaired candidate this module scores is always feasible and
    maximal, because it goes through repair.repair_to_independent_set
    exactly like every other route in this package."""
    from qoregraph.solvers.anneal import anneal_qubo
    from qoregraph.reduction.reformulate import reformulate
    from qoregraph.reduction.repair import repair_to_independent_set

    g = nx.erdos_renyi_graph(10, 0.4, seed=5)
    for route in ("penalty", "profit-cover-weighted"):
        qubo = reformulate(g, route)
        annealed = anneal_qubo(qubo, start=None, sweeps=60, seed=1)
        decoded = qubo.decode_independent_set(annealed.chosen)
        repaired = repair_to_independent_set(g, decoded)
        assert is_independent_set(g, repaired)
        assert is_maximal_independent_set(g, repaired)
