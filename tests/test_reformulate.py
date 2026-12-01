"""Brute-force cross-checks for the penalty and profit reformulations.

Both QUBOs are small enough on the test graphs here to enumerate every
bitstring directly with plain Python, independent of exact.py's bitmask
search, so the QUBO's own claimed optimum is checked against a third,
even more naive construction as well as the reduction engine's
notion of the answer.
"""

from __future__ import annotations

import itertools
import random

import networkx as nx
import pytest

from qoregraph.solvers.exact import exact_max_independent_set, exact_min_vertex_cover
from qoregraph.graphs import is_independent_set, total_node_weight
from qoregraph.reduction.reformulate import penalty_qubo, profit_cover_weighted_qubo, reformulate


def _brute_force_maximize(qubo, vertices):
    """argmax of qubo.evaluate over every subset of vertices, plain Python."""
    vertices = list(vertices)
    best_subset = frozenset()
    best_value = qubo.evaluate(best_subset)
    for r in range(len(vertices) + 1):
        for combo in itertools.combinations(vertices, r):
            value = qubo.evaluate(combo)
            if value > best_value:
                best_value = value
                best_subset = frozenset(combo)
    return best_subset, best_value


def _brute_force_maximizers(qubo, vertices):
    """Every argmax of qubo.evaluate, plain Python, so a route that ties
    is checked at all of its maximisers rather than at 1 of them."""
    vertices = list(vertices)
    best_value = None
    best: list = []
    for r in range(len(vertices) + 1):
        for combo in itertools.combinations(vertices, r):
            value = qubo.evaluate(combo)
            if best_value is None or value > best_value + 1e-9:
                best_value, best = value, [frozenset(combo)]
            elif abs(value - best_value) <= 1e-9:
                best.append(frozenset(combo))
    return best, best_value


# --- penalty route -----------------------------------------------------------


def test_penalty_lambda_choice_on_hand_graph():
    g = nx.Graph()
    g.add_edges_from([(0, 1), (1, 2), (0, 2), (2, 3)])  # triangle plus pendant
    qubo = penalty_qubo(g)
    assert qubo.linear == {0: 1.0, 1: 1.0, 2: 1.0, 3: 1.0}
    assert qubo.route == "penalty"
    assert all(c == -qubo.linear[0] - 1.0 for c in qubo.quadratic.values())


@pytest.mark.parametrize("seed", range(15))
def test_penalty_maximizer_is_exact_mwis_unweighted(seed):
    g = nx.erdos_renyi_graph(9, 0.35, seed=seed)
    qubo = penalty_qubo(g)
    best_subset, best_value = _brute_force_maximize(qubo, g.nodes)
    exact = exact_max_independent_set(g)
    assert best_value == pytest.approx(exact.value)
    decoded = qubo.decode_independent_set(best_subset)
    assert is_independent_set(g, decoded)
    assert total_node_weight(g, decoded) == pytest.approx(exact.value)


@pytest.mark.parametrize("seed", range(15))
def test_penalty_maximizer_is_exact_mwis_weighted(seed):
    g = nx.erdos_renyi_graph(9, 0.4, seed=seed)
    weights = {v: 1.0 + ((v * 17 + seed * 5) % 9) for v in g.nodes}
    nx.set_node_attributes(g, weights, "weight")
    qubo = penalty_qubo(g)
    best_subset, best_value = _brute_force_maximize(qubo, g.nodes)
    exact = exact_max_independent_set(g)
    assert best_value == pytest.approx(exact.value)
    decoded = qubo.decode_independent_set(best_subset)
    assert is_independent_set(g, decoded)


def test_penalty_rejects_negative_weight():
    g = nx.path_graph(3)
    g.nodes[0]["weight"] = -1.0
    with pytest.raises(ValueError):
        penalty_qubo(g)


def test_penalty_on_edgeless_graph_has_zero_quadratic():
    g = nx.Graph()
    g.add_nodes_from(range(4))
    qubo = penalty_qubo(g)
    assert qubo.quadratic == {}
    best_subset, best_value = _brute_force_maximize(qubo, g.nodes)
    assert best_subset == frozenset(g.nodes)  # nothing to conflict with
    assert best_value == 4.0


# --- profit route --------------------------------------------------------


def test_profit_formula_on_hand_graph():
    # Path 0-1-2, every weight 1, so the coverage reward is max(w) + 1 = 2:
    # linear coefficient is c * deg(i) - w_i, quadratic -c per edge.
    g = nx.path_graph(3)
    qubo = profit_cover_weighted_qubo(g)
    assert qubo.linear == {0: 2.0 * 1 - 1.0, 1: 2.0 * 2 - 1.0, 2: 2.0 * 1 - 1.0}
    assert qubo.quadratic == {frozenset((0, 1)): -2.0, frozenset((1, 2)): -2.0}


def test_profit_coverage_reward_tracks_the_largest_weight():
    g = nx.path_graph(3)
    nx.set_node_attributes(g, {0: 1.0, 1: 9.0, 2: 4.0}, "weight")
    qubo = profit_cover_weighted_qubo(g)
    reward = 10.0  # max(w) + 1
    assert qubo.quadratic == {frozenset((0, 1)): -reward, frozenset((1, 2)): -reward}
    assert qubo.linear == {0: reward * 1 - 1.0, 1: reward * 2 - 9.0, 2: reward * 1 - 4.0}


@pytest.mark.parametrize("seed", range(15))
def test_profit_max_value_matches_true_mvc_profit(seed):
    """The true minimum vertex cover is among the profit-maximal bitstrings,
    checked by comparing the global brute-force maximum to profit evaluated
    directly at the exact-engine minimum vertex cover."""
    g = nx.erdos_renyi_graph(9, 0.35, seed=seed)
    qubo = profit_cover_weighted_qubo(g)
    _, best_value = _brute_force_maximize(qubo, g.nodes)
    mvc = exact_min_vertex_cover(g)
    mvc_profit = qubo.evaluate(mvc.vertices)
    assert mvc_profit == pytest.approx(best_value), (
        "the true minimum vertex cover should achieve the global profit maximum"
    )


def test_profit_decode_is_vertex_complement():
    g = nx.path_graph(5)
    qubo = profit_cover_weighted_qubo(g)
    chosen = frozenset({0, 2})
    assert qubo.decode_independent_set(chosen) == frozenset(g.nodes) - chosen


def test_profit_maximiser_is_a_cover_on_the_former_tie_case():
    """The star-plus-lone-edge case that tied at coverage reward 1.

    At reward 1 an isolated pendant edge contributed 0 marginal profit
    either way, so a profit-maximal bitstring could be a partial cover
    whose decode is not independent. At reward max(w) + 1 covering that
    edge is a strict improvement, so the maximiser is a cover and its
    decode is independent without repair.
    """
    g = nx.Graph()
    g.add_edges_from([(0, 1), (0, 2), (0, 3), (0, 4), (0, 5), (6, 7)])  # star plus a lone edge
    qubo = profit_cover_weighted_qubo(g)
    full_cover_profit = qubo.evaluate({0, 6})  # star centre plus one lone-edge endpoint
    partial_profit = qubo.evaluate({0})  # skips the lone edge entirely
    assert full_cover_profit > partial_profit
    assert is_independent_set(g, qubo.decode_independent_set({0, 6}))


@pytest.mark.parametrize("seed", range(15))
def test_profit_maximiser_is_exact_mwis_weighted(seed):
    """Every profit maximiser decodes to an exact maximum-weight
    independent set, with no repair, on a weighted instance.

    This is the property coverage reward 1 does not have. The
    counterexample below is the reason the reward exists.
    """
    g = nx.erdos_renyi_graph(9, 0.35, seed=seed)
    rng = random.Random(seed)
    nx.set_node_attributes(g, {v: float(rng.randint(1, 7)) for v in g.nodes}, "weight")
    qubo = profit_cover_weighted_qubo(g)
    maximisers, _ = _brute_force_maximizers(qubo, g.nodes)
    optimum = exact_max_independent_set(g).value
    for chosen in maximisers:
        decoded = qubo.decode_independent_set(chosen)
        assert is_independent_set(g, decoded)
        assert sum(float(g.nodes[v].get("weight", 1.0)) for v in decoded) == pytest.approx(optimum)


def test_coverage_reward_of_one_fails_on_a_weighted_instance():
    """The counterexample the reward is set against, pinned so the
    reason for the reward cannot be lost.

    Path 0-1-2 with weights 1, 9, 4. At reward 1 the objective's unique
    maximiser is the empty set, which decodes to the whole vertex set
    and is not independent; the true minimum-weight cover {0, 2} scores
    below it. At the reward the package uses, the maximiser is that
    cover.
    """
    g = nx.path_graph(3)
    nx.set_node_attributes(g, {0: 1.0, 1: 9.0, 2: 4.0}, "weight")

    def profit_at_reward_one(chosen):
        chosen = set(chosen)
        covered = sum(1 for u, v in g.edges if u in chosen or v in chosen)
        return covered - sum(float(g.nodes[v]["weight"]) for v in chosen)

    assert profit_at_reward_one(set()) > profit_at_reward_one({0, 2})
    assert not is_independent_set(g, frozenset(g.nodes) - set())

    qubo = profit_cover_weighted_qubo(g)
    maximisers, _ = _brute_force_maximizers(qubo, g.nodes)
    assert maximisers == [frozenset({0, 2})]
    assert qubo.decode_independent_set(frozenset({0, 2})) == frozenset({1})


def test_profit_rejects_negative_weight():
    g = nx.path_graph(3)
    g.nodes[0]["weight"] = -1.0
    with pytest.raises(ValueError):
        profit_cover_weighted_qubo(g)


# --- dispatch ------------------------------------------------------------


def test_reformulate_dispatches_by_name():
    g = nx.path_graph(4)
    assert reformulate(g, "penalty").route == "penalty"
    assert reformulate(g, "profit-cover-weighted").route == "profit-cover-weighted"


def test_reformulate_rejects_unknown_route():
    g = nx.path_graph(3)
    with pytest.raises(ValueError):
        reformulate(g, "bogus")
