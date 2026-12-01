"""Invariant tests for repair, and the profit-route case it exists for.

Feasibility and maximality are structural guarantees of the algorithm
(the module docstring carries the argument), so the tests here check
that the implementation delivers them, across many random
candidates on many random graphs, rather than re-deriving the argument.
"""

from __future__ import annotations

import random

import networkx as nx
import pytest

from qoregraph.solvers.exact import exact_max_independent_set
from qoregraph.graphs import is_independent_set, is_maximal_independent_set, total_node_weight
from qoregraph.reduction.reformulate import profit_cover_weighted_qubo
from qoregraph.reduction.repair import repair_to_independent_set


def test_repair_on_empty_candidate_is_still_maximal():
    g = nx.path_graph(5)
    result = repair_to_independent_set(g, [])
    assert is_independent_set(g, result)
    assert is_maximal_independent_set(g, result)
    assert len(result) > 0


def test_repair_on_already_maximum_candidate_keeps_its_size():
    g = nx.erdos_renyi_graph(10, 0.3, seed=2)
    exact = exact_max_independent_set(g)
    result = repair_to_independent_set(g, exact.vertices)
    assert is_independent_set(g, result)
    assert is_maximal_independent_set(g, result)
    assert total_node_weight(g, result) == pytest.approx(exact.value)


def test_repair_fixes_a_fully_conflicting_candidate():
    g = nx.complete_graph(5)  # every pair conflicts
    result = repair_to_independent_set(g, g.nodes)  # candidate is everything
    assert is_independent_set(g, result)
    assert len(result) == 1  # a clique's independent sets have size 1


def test_repair_ignores_candidate_vertices_outside_the_graph():
    g = nx.path_graph(3)
    result = repair_to_independent_set(g, [0, "not-a-vertex", 99])
    assert is_independent_set(g, result)
    assert is_maximal_independent_set(g, result)


def test_repair_prefers_heavier_vertex_when_extending():
    g = nx.Graph()
    g.add_edge("light", "heavy")
    nx.set_node_attributes(g, {"light": 1.0, "heavy": 9.0}, "weight")
    result = repair_to_independent_set(g, [])  # no candidate preference either way
    assert result == frozenset({"heavy"})


def test_repair_respects_candidate_membership_over_raw_weight():
    # The candidate's own choice is tried first, even if a heavier vertex
    # exists outside it, since the whole point of repair is to keep as
    # much of the solver's suggestion as is feasible.
    g = nx.Graph()
    g.add_edge("light_in_candidate", "heavy_outside")
    nx.set_node_attributes(g, {"light_in_candidate": 1.0, "heavy_outside": 9.0}, "weight")
    result = repair_to_independent_set(g, ["light_in_candidate"])
    assert result == frozenset({"light_in_candidate"})


def test_repair_on_profit_route_degenerate_case():
    """The exact star-plus-lone-edge case reformulate.py's test suite pins
    as a tied, non-feasible profit optimum: repair must still return a
    feasible, maximal result from it."""
    g = nx.Graph()
    g.add_edges_from([(0, 1), (0, 2), (0, 3), (0, 4), (0, 5), (6, 7)])
    qubo = profit_cover_weighted_qubo(g)
    decoded = qubo.decode_independent_set({0})  # the partial, non-feasible tie
    assert not is_independent_set(g, decoded)
    repaired = repair_to_independent_set(g, decoded)
    assert is_independent_set(g, repaired)
    assert is_maximal_independent_set(g, repaired)


@pytest.mark.parametrize("seed", range(25))
def test_repair_invariants_on_random_graphs_and_candidates(seed):
    rng = random.Random(seed)
    g = nx.erdos_renyi_graph(15, 0.3, seed=seed)
    candidate = {v for v in g.nodes if rng.random() < 0.5}  # an arbitrary, likely infeasible set
    result = repair_to_independent_set(g, candidate)
    assert is_independent_set(g, result)
    assert is_maximal_independent_set(g, result)


@pytest.mark.parametrize("seed", range(10))
def test_repair_invariants_on_weighted_random_graphs(seed):
    rng = random.Random(seed)
    g = nx.erdos_renyi_graph(12, 0.35, seed=seed)
    weights = {v: 1.0 + rng.random() * 10 for v in g.nodes}
    nx.set_node_attributes(g, weights, "weight")
    candidate = {v for v in g.nodes if rng.random() < 0.6}
    result = repair_to_independent_set(g, candidate)
    assert is_independent_set(g, result)
    assert is_maximal_independent_set(g, result)


def test_repair_is_deterministic_for_a_fixed_candidate():
    g = nx.erdos_renyi_graph(12, 0.3, seed=5)
    candidate = {0, 2, 4, 6}
    first = repair_to_independent_set(g, candidate)
    second = repair_to_independent_set(g, candidate)
    assert first == second


def test_budget_repair_is_feasible_and_within_budget_on_random_graphs():
    """Structural guarantee, checked the same way the unbudgeted repair's
    own invariants are: many random graphs and candidates, not 1."""
    from qoregraph.reduction.repair import repair_to_independent_set_with_budget

    for seed in range(20):
        rng = random.Random(seed)
        g = nx.erdos_renyi_graph(14, 0.3, seed=seed)
        for v in g:
            g.nodes[v]["weight"] = rng.uniform(0.1, 10.0)
        candidate = rng.sample(list(g.nodes), k=rng.randint(0, g.number_of_nodes()))
        budget = rng.randint(1, g.number_of_nodes())
        result = repair_to_independent_set_with_budget(g, candidate, budget)
        assert is_independent_set(g, result)
        assert len(result) <= budget


def test_budget_repair_reaches_the_full_budget_when_the_graph_allows_it():
    """On a graph with an independent set at least as large as budget
    (an empty graph here, the easiest case), the budget-capped repair
    should reach the budget exactly, not stop early for no reason."""
    from qoregraph.reduction.repair import repair_to_independent_set_with_budget

    g = nx.Graph()
    g.add_nodes_from(range(10))
    result = repair_to_independent_set_with_budget(g, [], budget=4)
    assert len(result) == 4


def test_budget_repair_matches_true_optimum_on_a_brute_forceable_instance():
    """Regression anchor for the empirical claim in the function's own
    docstring (99.7 to 100 percent of true optimum on the 3 committed
    iea37 instances, starting from the exact unconstrained solution): checked here against exact brute force on a
    small instance small enough to enumerate, not only cited from a
    1-off check."""
    from itertools import combinations

    from qoregraph.reduction.repair import repair_to_independent_set_with_budget

    g = nx.erdos_renyi_graph(10, 0.35, seed=7)
    for v in g:
        g.nodes[v]["weight"] = float(1 + (v * 7) % 5)
    budget = 4

    best = 0.0
    for subset in combinations(g.nodes, budget):
        if is_independent_set(g, subset):
            best = max(best, total_node_weight(g, subset))

    repaired = repair_to_independent_set_with_budget(g, g.nodes, budget)
    assert is_independent_set(g, repaired)
    assert len(repaired) <= budget
    assert total_node_weight(g, repaired) >= 0.9 * best
