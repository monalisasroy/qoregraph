"""Cross-checks for the classical baselines.

HiGHS is checked against exact.py on small graphs: a branch-and-cut MILP
solver and a brute-force bitmask search share no code, so agreement
between them is a cross-check of the MILP formulation, not a
comparison of a method against itself. Greedy is checked only for the
feasibility and maximality it always promises; it is a heuristic and is
not expected to match the exact optimum. The weighted constructor is
additionally pinned equal to the unweighted one where every weight is
equal, which is the reduction its docstring claims.
"""

from __future__ import annotations

import random

import networkx as nx
import pytest

from qoregraph.solvers.baselines import (
    greedy_independent_set,
    greedy_weight_independent_set,
    highs_max_independent_set,
)
from qoregraph.solvers.exact import exact_max_independent_set
from qoregraph.graphs import is_independent_set, is_maximal_independent_set, total_node_weight


def test_greedy_on_star_picks_all_leaves():
    g = nx.star_graph(5)  # centre has degree 5, every leaf has degree 1
    result = greedy_independent_set(g)
    assert result == frozenset({1, 2, 3, 4, 5})


def test_greedy_is_always_feasible_and_maximal():
    for seed in range(15):
        g = nx.erdos_renyi_graph(20, 0.3, seed=seed)
        result = greedy_independent_set(g)
        assert is_independent_set(g, result)
        assert is_maximal_independent_set(g, result)


def test_greedy_on_empty_graph():
    g = nx.Graph()
    assert greedy_independent_set(g) == frozenset()


def test_greedy_on_edgeless_graph_takes_everything():
    g = nx.Graph()
    g.add_nodes_from(range(5))
    assert greedy_independent_set(g) == frozenset(range(5))


@pytest.mark.parametrize("seed", range(20))
def test_highs_matches_exact_unweighted(seed):
    g = nx.erdos_renyi_graph(14, 0.3, seed=seed)
    exact = exact_max_independent_set(g)
    result = highs_max_independent_set(g)
    assert is_independent_set(g, result)
    assert total_node_weight(g, result) == pytest.approx(exact.value)


@pytest.mark.parametrize("seed", range(15))
def test_highs_matches_exact_weighted(seed):
    g = nx.erdos_renyi_graph(13, 0.35, seed=seed)
    weights = {v: 1.0 + ((v * 23 + seed * 7) % 13) for v in g.nodes}
    nx.set_node_attributes(g, weights, "weight")
    exact = exact_max_independent_set(g)
    result = highs_max_independent_set(g)
    assert is_independent_set(g, result)
    assert total_node_weight(g, result) == pytest.approx(exact.value)


@pytest.mark.parametrize("seed", range(6))
def test_highs_matches_exact_on_random_regular(seed):
    g = nx.random_regular_graph(3, 16, seed=seed)
    exact = exact_max_independent_set(g)
    result = highs_max_independent_set(g)
    assert total_node_weight(g, result) == pytest.approx(exact.value)


def test_highs_on_larger_instance_than_exact_can_reach():
    # 30 vertices is past exact.py's MAX_EXACT_N guard; HiGHS is exactly
    # the solver that stands in past that point.
    g = nx.random_regular_graph(3, 30, seed=1)
    result = highs_max_independent_set(g)
    assert is_independent_set(g, result)
    assert is_maximal_independent_set(g, result)


def test_highs_on_empty_graph():
    g = nx.Graph()
    assert highs_max_independent_set(g) == frozenset()


def test_highs_on_edgeless_graph_takes_everything():
    g = nx.Graph()
    g.add_nodes_from(range(4))
    assert highs_max_independent_set(g) == frozenset(range(4))


def test_highs_rejects_negative_weight():
    g = nx.path_graph(3)
    g.nodes[0]["weight"] = -1.0
    with pytest.raises(ValueError):
        highs_max_independent_set(g)


# --- the weighted greedy floor ------------------------------------------------


@pytest.mark.parametrize("seed", range(12))
def test_greedy_weight_reduces_to_greedy_on_an_unweighted_instance(seed):
    """Where every weight is equal the largest w(v) / (deg(v) + 1) is the
    smallest degree, so the 2 constructors are the same algorithm and
    must return the same set, tie-break included."""
    g = nx.erdos_renyi_graph(14, 0.3, seed=seed)
    assert greedy_weight_independent_set(g) == greedy_independent_set(g)


def test_greedy_weight_takes_the_heavy_centre_a_degree_rule_misses():
    """A star whose centre carries the weight: degree order takes the
    leaves, the weighted rule takes the centre, and the centre is the
    maximum-weight independent set."""
    g = nx.star_graph(6)
    nx.set_node_attributes(g, {v: 1.0 for v in g.nodes}, "weight")
    g.nodes[0]["weight"] = 100.0
    assert greedy_independent_set(g) == frozenset(range(1, 7))
    assert greedy_weight_independent_set(g) == frozenset({0})
    assert total_node_weight(g, greedy_weight_independent_set(g)) == pytest.approx(100.0)


@pytest.mark.parametrize("seed", range(12))
def test_greedy_weight_returns_a_maximal_independent_set(seed):
    g = nx.erdos_renyi_graph(15, 0.25, seed=seed)
    rng = random.Random(seed)
    nx.set_node_attributes(g, {v: float(rng.randint(1, 9)) for v in g.nodes}, "weight")
    result = greedy_weight_independent_set(g)
    assert is_independent_set(g, result)
    assert is_maximal_independent_set(g, result)


@pytest.mark.parametrize("seed", range(12))
def test_greedy_weight_never_exceeds_the_exact_weighted_optimum(seed):
    g = nx.erdos_renyi_graph(13, 0.3, seed=seed)
    rng = random.Random(100 + seed)
    nx.set_node_attributes(g, {v: float(rng.randint(1, 9)) for v in g.nodes}, "weight")
    assert total_node_weight(g, greedy_weight_independent_set(g)) <= exact_max_independent_set(g).value


@pytest.mark.parametrize("seed", range(5))
def test_highs_with_budget_matches_brute_force(seed):
    """highs_max_independent_set's own budget row, cross-checked against
    exact brute force over every budget-sized independent set, on an
    instance small enough to enumerate. A different route (MILP with
    an added constraint row) from exact_max_independent_set's own
    brute-force search, sharing no algebra with it."""
    from itertools import combinations

    g = nx.erdos_renyi_graph(9, 0.4, seed=seed)
    rng = random.Random(seed)
    for v in g:
        g.nodes[v]["weight"] = rng.uniform(0.1, 10.0)
    budget = 3

    best = 0.0
    for subset in combinations(g.nodes, budget):
        if is_independent_set(g, subset):
            best = max(best, total_node_weight(g, subset))

    chosen = highs_max_independent_set(g, budget=budget)
    assert is_independent_set(g, chosen)
    assert len(chosen) <= budget
    assert total_node_weight(g, chosen) == pytest.approx(best)


def test_highs_with_budget_none_is_unchanged():
    """budget=None (the default) must reproduce the unbudgeted function
    exactly, not merely approximately; every existing caller depends
    on this."""
    g = nx.erdos_renyi_graph(12, 0.3, seed=3)
    for v in g:
        g.nodes[v]["weight"] = float(1 + v % 4)
    assert highs_max_independent_set(g, budget=None) == highs_max_independent_set(g)


def test_highs_rejects_non_positive_budget():
    g = nx.erdos_renyi_graph(6, 0.4, seed=1)
    with pytest.raises(ValueError, match="budget must be a positive integer"):
        highs_max_independent_set(g, budget=0)
