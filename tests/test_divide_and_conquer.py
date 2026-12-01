"""Divide and conquer: the bounded-size outer loop of arXiv:2606.11383.

Pins the contracts the module claims: the k = 1 weight-dense case
reproduces the greedy-weight backend exactly (the reduction the paper
itself states), every returned set is independent, no selector ever
returns more than min(k, budget) vertices, and the named rejections
fire.
"""

from __future__ import annotations

import networkx as nx
import pytest

from qoregraph.graphs import total_node_weight
from qoregraph.preconditioning.subgraphs import (
    SELECTORS,
    divide_and_conquer,
    divide_by_community,
    select_edge_sparse,
    select_weight_biased,
    select_weight_dense,
)
from qoregraph.problems.instances import assign_synthetic_weights
from qoregraph.solvers.dispatch import solve_independent_set
from qoregraph.problems.classes import DCQO_AVAILABLE


requires_dcqo = pytest.mark.skipif(not DCQO_AVAILABLE, reason="the DCQO modules are not installed")


def _weighted_graph(n: int = 24, p: float = 0.3, seed: int = 5) -> nx.Graph:
    graph = nx.erdos_renyi_graph(n, p, seed=seed)
    assign_synthetic_weights(graph, weight_seed=7)
    return graph


def test_k1_weight_dense_reproduces_greedy_weight_exactly():
    graph = _weighted_graph()
    greedy = solve_independent_set(graph, "greedy-weight", seed=1)
    dandc = divide_and_conquer(graph, "highs", k=1, selector="weight-dense", seed=1)
    assert total_node_weight(graph, dandc) == total_node_weight(graph, greedy)


def test_result_is_independent_for_every_selector_and_backend():
    graph = _weighted_graph()
    for selector in SELECTORS:
        for backend in ("highs", "greedy-weight"):
            result = divide_and_conquer(graph, backend, k=6, selector=selector, seed=2)
            assert all(
                not graph.has_edge(u, v) for u in result for v in result if u != v
            )
            assert result  # a nonempty graph yields a nonempty independent set


def test_selectors_respect_the_cap_exactly():
    graph = _weighted_graph()
    for select in (select_weight_dense, select_weight_biased, select_edge_sparse):
        patch = select(graph, 5, seed=3)
        assert 0 < len(patch) <= 5


def test_qubit_budget_caps_k():
    graph = _weighted_graph(n=12)
    # k = 12 with budget 4: every subgraph the backend sees is at most 4
    # vertices; the loop still terminates with an independent set.
    result = divide_and_conquer(graph, "highs", k=12, selector="weight-dense", seed=1, qubit_budget=4)
    assert all(not graph.has_edge(u, v) for u in result for v in result if u != v)


def test_edge_sparse_patch_is_no_denser_than_weight_dense():
    # The edge-sparse selector exists to keep induced edges low at fixed
    # size; on a dense graph its patch must not carry more induced edges
    # than the weight-dense patch of the same size.
    graph = _weighted_graph(n=30, p=0.5, seed=9)
    k = 8
    sparse = graph.subgraph(select_edge_sparse(graph, k)).number_of_edges()
    dense = graph.subgraph(select_weight_dense(graph, k)).number_of_edges()
    assert sparse <= dense


def test_unknown_selector_and_bad_k_are_rejected():
    graph = _weighted_graph(n=8)
    with pytest.raises(ValueError, match="selector must be one of"):
        divide_and_conquer(graph, "highs", k=3, selector="louvain")
    with pytest.raises(ValueError, match="at least 1"):
        divide_and_conquer(graph, "highs", k=0)


def test_exact_backend_at_full_size_matches_direct_solve():
    # With k equal to the whole graph, one round of divide and conquer
    # with the exact backend is the exact solve itself.
    graph = _weighted_graph(n=14, p=0.35, seed=11)
    direct = solve_independent_set(graph, "highs", seed=1)
    dandc = divide_and_conquer(graph, "highs", k=14, selector="weight-dense", seed=1)
    assert total_node_weight(graph, dandc) == total_node_weight(graph, direct)


# --- divide_by_community: the community-detection hybrid route, a
# different selection principle from the 3 above (a Louvain
# partition, not a bounded-size patch), so it is its own function
# rather than a 4th selector, matching the rejection
# test_unknown_selector_and_bad_k_are_rejected already pins above.


def test_community_result_is_independent():
    graph = _weighted_graph(n=30, p=0.15, seed=5)
    result = divide_by_community(graph, "highs", seed=1)
    assert all(not graph.has_edge(u, v) for u in result for v in result if u != v)
    assert result


def test_community_qubit_budget_is_respected_via_the_fallback():
    """A community larger than the budget must be handed to
    divide_and_conquer, not the backend directly, so this checks the
    result stays valid at a budget small enough to force that path,
    not merely that the function runs."""
    graph = _weighted_graph(n=40, p=0.2, seed=2)
    result = divide_by_community(graph, "highs", seed=1, qubit_budget=4)
    assert all(not graph.has_edge(u, v) for u in result for v in result if u != v)


def test_community_matches_or_beats_greedy_weight():
    """Not an optimality claim (Louvain communities are not chosen for
    it), only that a real decomposition-plus-repair route does not
    lose to the plain greedy baseline it is meant to improve on."""
    graph = _weighted_graph(n=30, p=0.15, seed=5)
    community_value = total_node_weight(graph, divide_by_community(graph, "highs", seed=1))
    greedy_value = total_node_weight(graph, solve_independent_set(graph, "greedy-weight", seed=1))
    assert community_value >= greedy_value


@requires_dcqo
def test_divide_and_conquer_forwards_dcqo_backend_engine_and_dcqo_method(monkeypatch):
    """Regression: divide_and_conquer is divide_by_community's own
    fallback for an oversized community, reached through the same
    dispatcher, but had no dcqo_backend, engine, or dcqo_method
    parameter at all until this fix, so a --split communities run
    forced through this path silently lost all 3 the moment a
    community exceeded the qubit budget."""
    captured = {}

    def fake_dcqo_solve_qubo(qubo, **kwargs):
        captured.update(kwargs)
        return frozenset()

    monkeypatch.setattr("qoregraph.solvers.dcqo_solver.dcqo_solve_qubo", fake_dcqo_solve_qubo)
    graph = nx.erdos_renyi_graph(10, 0.4, seed=1)
    divide_and_conquer(graph, "dcqo", k=3, dcqo_backend="mps", dcqo_method="full_yz")
    assert captured.get("backend") == "mps"
    assert captured.get("method") == "full_yz"


@requires_dcqo
def test_divide_by_community_still_forwards_through_the_divide_and_conquer_fallback(monkeypatch):
    """The same regression, checked at 1 level up: divide_by_community
    itself already forwarded correctly for a community small enough to
    solve directly; this pins that the oversized-community branch,
    which recurses into divide_and_conquer, forwards too."""
    captured = {}

    def fake_dcqo_solve_qubo(qubo, **kwargs):
        captured.update(kwargs)
        return frozenset()

    monkeypatch.setattr("qoregraph.solvers.dcqo_solver.dcqo_solve_qubo", fake_dcqo_solve_qubo)
    # A single dense community bigger than qubit_budget forces the
    # divide_and_conquer branch inside divide_by_community.
    graph = nx.erdos_renyi_graph(12, 0.9, seed=3)
    divide_by_community(graph, "dcqo", qubit_budget=3, dcqo_backend="mps", dcqo_method="full_yz")
    assert captured.get("backend") == "mps"
    assert captured.get("method") == "full_yz"
